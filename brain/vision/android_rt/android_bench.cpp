// Independent Android ONNX Runtime multi-backend benchmark & verifier.
// Supports CPU, XNNPACK, NNAPI (FP32 / FP16 / CPU_DISABLED), INT8 QDQ models,
// configurable threads, intra-op spinning, CPU core affinity, fixed-shape caching,
// and exact output dumping for cross-device accuracy verification.
#include <onnxruntime_cxx_api.h>
#include <nnapi_provider_factory.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <sched.h>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace std;
using Clock = chrono::steady_clock;

static double ms_since(Clock::time_point t0) {
  return chrono::duration<double, milli>(Clock::now() - t0).count();
}

static string read_first_line(const string& path) {
  ifstream f(path);
  string line;
  if (f && getline(f, line)) return line;
  return "";
}

static void apply_affinity(const string& hex_mask) {
  if (hex_mask.empty() || hex_mask == "none") return;
  uint64_t mask = stoull(hex_mask, nullptr, 16);
  cpu_set_t set;
  CPU_ZERO(&set);
  for (int i = 0; i < 64; ++i) {
    if (mask & (1ULL << i)) CPU_SET(i, &set);
  }
  if (sched_setaffinity(0, sizeof(set), &set) != 0) {
    cerr << "WARN sched_setaffinity failed for mask 0x" << hex_mask << endl;
  }
}

struct Config {
  string backend = "xnn";      // cpu | xnn | nnapi_fp32 | nnapi_fp16 | nnapi_fp16_nocpu
  string small_backend = "";   // optional EP override for action_v23 & strip_v23 (e.g. "xnn")
  int threads = 4;
  int small_threads = 0;       // if >0, threads for action_v23 & strip_v23
  int spin = 0;
  string shape_mode = "padded"; // dynamic | fixed | padded | exact_fixed
  int save = 0;
  string plan_file = "order.txt";
  string model_dir = ".";
  string model_suffix = "";    // e.g. "_int8"
  string affinity = "none";
  string out_dir = "out";
  int graph_opt = 99;          // 0=disable, 1=basic, 2=extended, 99=all
  int repeat = 1;
  int pace_ms = 0;             // if >0, pace each distinct frame on a wall-clock period (ms)
};

struct PlanRow {
  string frame, id, net;
  vector<int64_t> shape;
  size_t real_elems = 1;
  vector<string> out_names;
};

static Config parse_args(int argc, char** argv) {
  Config c;
  for (int i = 1; i + 1 < argc; i += 2) {
    string k = argv[i], v = argv[i + 1];
    if (k == "--backend") c.backend = v;
    else if (k == "--small-backend") c.small_backend = v;
    else if (k == "--threads") c.threads = stoi(v);
    else if (k == "--small-threads") c.small_threads = stoi(v);
    else if (k == "--spin") c.spin = stoi(v);
    else if (k == "--shape") c.shape_mode = v;
    else if (k == "--save") c.save = stoi(v);
    else if (k == "--plan") c.plan_file = v;
    else if (k == "--model-dir") c.model_dir = v;
    else if (k == "--suffix") c.model_suffix = v;
    else if (k == "--affinity") c.affinity = v;
    else if (k == "--out") c.out_dir = v;
    else if (k == "--opt") c.graph_opt = stoi(v);
    else if (k == "--repeat") c.repeat = stoi(v);
    else if (k == "--pace-ms") c.pace_ms = stoi(v);
    else throw runtime_error("unknown arg: " + k);
  }
  return c;
}

static int64_t pad_faces_batch(int64_t b, const string& mode) {
  if (mode == "padded") {
    if (b <= 16) return 16;
    if (b <= 32) return 32;
    return 64;
  }
  if (mode == "padded_small") {
    if (b <= 4) return 4;
    if (b <= 8) return 8;
    if (b <= 16) return 16;
    if (b <= 32) return 32;
    return 64;
  }
  return b;
}

int main(int argc, char** argv) try {
  Config cfg = parse_args(argc, argv);
  apply_affinity(cfg.affinity);

  cout << "META backend=" << cfg.backend
       << " threads=" << cfg.threads
       << " spin=" << cfg.spin
       << " shape=" << cfg.shape_mode
       << " suffix=" << (cfg.model_suffix.empty() ? "fp32" : cfg.model_suffix)
       << " affinity=" << cfg.affinity
       << " cpu=" << sched_getcpu()
       << " cpuset=" << read_first_line("/proc/self/cpuset")
       << endl;

  Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "vision_rt");
  Ort::SessionOptions base_opts;
  base_opts.SetInterOpNumThreads(1);
  base_opts.AddConfigEntry("session.intra_op.allow_spinning", cfg.spin ? "1" : "0");
  if (cfg.graph_opt == 0) base_opts.SetGraphOptimizationLevel(ORT_DISABLE_ALL);
  else if (cfg.graph_opt == 1) base_opts.SetGraphOptimizationLevel(ORT_ENABLE_BASIC);
  else if (cfg.graph_opt == 2) base_opts.SetGraphOptimizationLevel(ORT_ENABLE_EXTENDED);
  else base_opts.SetGraphOptimizationLevel(ORT_ENABLE_ALL);

  if (cfg.backend == "cpu") {
    base_opts.SetIntraOpNumThreads(cfg.threads);
  } else if (cfg.backend == "xnn") {
    base_opts.SetIntraOpNumThreads(1);
    base_opts.AppendExecutionProvider("XNNPACK", {{"intra_op_num_threads", to_string(cfg.threads)}});
  } else if (cfg.backend == "nnapi_fp32" || cfg.backend == "nnapi_fp16" || cfg.backend == "nnapi_fp16_nocpu") {
    base_opts.SetIntraOpNumThreads(cfg.threads);
    uint32_t flags = NNAPI_FLAG_USE_NONE;
    if (cfg.backend == "nnapi_fp16") flags |= NNAPI_FLAG_USE_FP16;
    if (cfg.backend == "nnapi_fp16_nocpu") flags |= (NNAPI_FLAG_USE_FP16 | NNAPI_FLAG_CPU_DISABLED);
    Ort::ThrowOnError(OrtSessionOptionsAppendExecutionProvider_Nnapi(base_opts, flags));
  } else {
    throw runtime_error("unsupported backend: " + cfg.backend);
  }

  Ort::AllocatorWithDefaultOptions alloc;
  map<string, Ort::Session> nets;
  auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

  ifstream plan(cfg.plan_file);
  if (!plan) throw runtime_error("cannot open plan: " + cfg.plan_file);

  vector<PlanRow> rows;
  {
    string frame, id, net;
    int ndim = 0;
    while (plan >> frame >> id >> net >> ndim) {
      PlanRow r;
      r.frame = frame; r.id = id; r.net = net;
      r.shape.resize(ndim);
      r.real_elems = 1;
      for (auto& d : r.shape) {
        plan >> d;
        r.real_elems *= static_cast<size_t>(d);
      }
      int nout = 0;
      plan >> nout;
      r.out_names.resize(nout);
      for (auto& k : r.out_names) plan >> k;
      rows.push_back(move(r));
    }
  }

  set<string> seen_nets;
  auto pace_origin = Clock::now();
  bool pace_started = false;
  int paced_idx = 0;
  string prev_frame = "";

  for (int rep = 0; rep < cfg.repeat; ++rep) {
    for (const auto& r : rows) {
      if (rep > 0 && r.frame == "warm") continue;
      if (cfg.pace_ms > 0 && r.frame != "warm" && r.frame != prev_frame) {
        if (!pace_started) {
          pace_origin = Clock::now();
          pace_started = true;
        } else {
          auto target = pace_origin + chrono::milliseconds(static_cast<int64_t>(paced_idx) * cfg.pace_ms);
          auto now = Clock::now();
          if (now < target) this_thread::sleep_until(target);
        }
        prev_frame = r.frame;
        paced_idx++;
      }
      const string& frame = r.frame;
      const string& id = r.id;
      const string& net = r.net;
      seen_nets.insert(net);
      vector<int64_t> shape = r.shape;
      size_t real_elems = r.real_elems;
      vector<const char*> ops;
      ops.reserve(r.out_names.size());
      for (const auto& k : r.out_names) ops.push_back(k.c_str());

      int64_t real_batch = shape[0];
      bool is_static_mode = (cfg.shape_mode != "dynamic");
      if (net == "faces_v24" && (cfg.shape_mode == "padded" || cfg.shape_mode == "padded_small")) {
        shape[0] = pad_faces_batch(real_batch, cfg.shape_mode);
      }

      string session_key = net;
      bool fix_this = is_static_mode && (net == "finder_v24" || net == "faces_v24");
      if (cfg.backend.rfind("nnapi", 0) == 0) fix_this = true;
      if (fix_this) {
        ostringstream oss;
        oss << net;
        for (auto d : shape) oss << "_" << d;
        session_key = oss.str();
      }

      if (!nets.count(session_key)) {
        auto t0 = Clock::now();
        Ort::SessionOptions opts = base_opts.Clone();
        bool is_small = (net == "action_v23" || net == "strip_v23");
        if (is_small && cfg.small_backend == "xnn") {
          Ort::SessionOptions sopts;
          sopts.SetInterOpNumThreads(1);
          sopts.SetIntraOpNumThreads(1);
          sopts.AddConfigEntry("session.intra_op.allow_spinning", cfg.spin ? "1" : "0");
          sopts.SetGraphOptimizationLevel(ORT_ENABLE_ALL);
          int st = cfg.small_threads > 0 ? cfg.small_threads : cfg.threads;
          sopts.AppendExecutionProvider("XNNPACK", {{"intra_op_num_threads", to_string(st)}});
          opts = std::move(sopts);
        } else if (cfg.small_threads > 0 && is_small && cfg.backend == "cpu") {
          opts.SetIntraOpNumThreads(cfg.small_threads);
        }
        if (fix_this) {
          if (net == "finder_v24") {
            Ort::ThrowOnError(Ort::GetApi().AddFreeDimensionOverrideByName(opts, "batch", shape[0]));
            Ort::ThrowOnError(Ort::GetApi().AddFreeDimensionOverrideByName(opts, "height", shape[2]));
            Ort::ThrowOnError(Ort::GetApi().AddFreeDimensionOverrideByName(opts, "width", shape[3]));
          } else if (net == "faces_v24") {
            Ort::ThrowOnError(Ort::GetApi().AddFreeDimensionOverrideByName(opts, "batch", shape[0]));
          }
        }
        string model_path = cfg.model_dir + "/" + net;
        if (!cfg.model_suffix.empty() && (net == "finder_v24" || net == "faces_v24")) {
          model_path += cfg.model_suffix;
        }
        model_path += ".onnx";
        nets.emplace(session_key, Ort::Session(env, model_path.c_str(), opts));
        cout << "LOAD " << session_key << " " << ms_since(t0) << endl;
      }

      auto& session = nets.at(session_key);
      auto in_name_alloc = session.GetInputNameAllocated(0, alloc);
      const char* input_name = in_name_alloc.get();

      size_t padded_elems = (real_elems / static_cast<size_t>(real_batch)) * static_cast<size_t>(shape[0]);
      vector<float> x(padded_elems, 0.0f);
      {
        ifstream in_file(id + ".bin", ios::binary);
        if (!in_file.read(reinterpret_cast<char*>(x.data()), static_cast<streamsize>(real_elems * sizeof(float)))) {
          throw runtime_error("failed reading input " + id + ".bin");
        }
      }
      auto input_tensor = Ort::Value::CreateTensor<float>(mem, x.data(), x.size(), shape.data(), shape.size());

      auto t0 = Clock::now();
      auto outputs = session.Run(Ort::RunOptions{nullptr}, &input_name, &input_tensor, 1, ops.data(), ops.size());
      double took = ms_since(t0);

      // Verify output integrity strictly (catch dynamic-batch truncation bugs!)
      if (net == "faces_v24") {
        size_t got_elems = outputs[0].GetTensorTypeAndShapeInfo().GetElementCount();
        if (got_elems != static_cast<size_t>(28 * shape[0])) {
          throw runtime_error("faces_v24 output element mismatch: got " + to_string(got_elems) +
                              " expected " + to_string(28 * shape[0]));
        }
      }
      for (auto& out_t : outputs) {
        auto info = out_t.GetTensorTypeAndShapeInfo();
        if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
          throw runtime_error("non-float output");
        }
        const float* ptr = out_t.GetTensorData<float>();
        size_t cnt = info.GetElementCount();
        for (size_t k = 0; k < cnt; ++k) {
          if (!isfinite(ptr[k])) throw runtime_error("nonfinite output in " + id);
        }
      }

      string frame_tag = (cfg.repeat > 1 && frame != "warm") ? (frame + "#r" + to_string(rep)) : frame;
      cout << "RUN " << frame_tag << " " << id << " " << net << " " << took << " cpu=" << sched_getcpu() << endl;

      if (cfg.save && rep == 0 && frame != "warm") {
        ofstream out_file(cfg.out_dir + "/" + id + ".raw", ios::binary);
        for (auto& out_t : outputs) {
          auto info = out_t.GetTensorTypeAndShapeInfo();
          size_t write_cnt = (net == "faces_v24")
                                 ? static_cast<size_t>(real_batch * 28)
                                 : info.GetElementCount();
          out_file.write(reinterpret_cast<const char*>(out_t.GetTensorData<float>()),
                         static_cast<streamsize>(write_cnt * sizeof(float)));
        }
        if (!out_file) throw runtime_error("failed writing output for " + id);
      }
    }
  }
  string hwm = "NA", rss = "NA";
  {
    ifstream sf("/proc/self/status");
    string line;
    while (getline(sf, line)) {
      if (line.rfind("VmHWM:", 0) == 0) hwm = line;
      else if (line.rfind("VmRSS:", 0) == 0) rss = line;
    }
  }
  cout << "MEM " << hwm << " | " << rss << endl;
  cout << "DONE nets=" << seen_nets.size() << " sessions=" << nets.size() << endl;
  return 0;
} catch (const exception& e) {
  cerr << "ERROR: " << e.what() << endl;
  return 1;
}
