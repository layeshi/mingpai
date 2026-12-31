// JNI wrapper running the exact same ONNX Runtime benchmark core in Android foreground top-app.
#include <jni.h>
#include <nnapi_provider_factory.h>
#include <onnxruntime_cxx_api.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <map>
#include <sched.h>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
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

static int64_t pad_faces_batch(int64_t b, const string& mode) {
  if (mode == "padded") return b <= 16 ? 16 : (b <= 32 ? 32 : 64);
  if (mode == "padded_small") {
    if (b <= 4) return 4;
    if (b <= 8) return 8;
    if (b <= 16) return 16;
    if (b <= 32) return 32;
    return 64;
  }
  return b;
}

static string jstr(JNIEnv* env, jstring s) {
  if (!s) return "";
  const char* p = env->GetStringUTFChars(s, nullptr);
  string r(p ? p : "");
  env->ReleaseStringUTFChars(s, p);
  return r;
}

extern "C" JNIEXPORT jint JNICALL Java_visionbench_MainActivity_runBenchNative(
    JNIEnv* env, jobject, jstring jWorkDir, jstring jBackend, jint threads, jint spin,
    jstring jShape, jstring jPlan, jstring jSuffix, jstring jAffinity, jint save,
    jstring jOutDir, jstring jLogPath) {
  string work_dir = jstr(env, jWorkDir);
  string backend = jstr(env, jBackend);
  string shape_mode = jstr(env, jShape);
  string plan_file = jstr(env, jPlan);
  string model_suffix = jstr(env, jSuffix);
  string affinity = jstr(env, jAffinity);
  string out_dir = jstr(env, jOutDir);
  string log_path = jstr(env, jLogPath);

  ofstream log(log_path);
  try {
    if (!affinity.empty() && affinity != "none") {
      uint64_t mask = stoull(affinity, nullptr, 16);
      cpu_set_t set;
      CPU_ZERO(&set);
      for (int i = 0; i < 64; ++i)
        if (mask & (1ULL << i)) CPU_SET(i, &set);
      sched_setaffinity(0, sizeof(set), &set);
    }

    log << "META context=foreground_activity backend=" << backend << " threads=" << threads
        << " spin=" << spin << " shape=" << shape_mode
        << " suffix=" << (model_suffix.empty() ? "fp32" : model_suffix)
        << " affinity=" << affinity << " cpu=" << sched_getcpu()
        << " cpuset=" << read_first_line("/proc/self/cpuset") << endl;

    Ort::Env ort_env(ORT_LOGGING_LEVEL_WARNING, "vision_fg");
    Ort::SessionOptions base_opts;
    base_opts.SetInterOpNumThreads(1);
    base_opts.AddConfigEntry("session.intra_op.allow_spinning", spin ? "1" : "0");
    base_opts.SetGraphOptimizationLevel(ORT_ENABLE_ALL);

    if (backend == "cpu") {
      base_opts.SetIntraOpNumThreads(threads);
    } else if (backend == "xnn") {
      base_opts.SetIntraOpNumThreads(1);
      base_opts.AppendExecutionProvider("XNNPACK", {{"intra_op_num_threads", to_string(threads)}});
    } else if (backend == "nnapi_fp32" || backend == "nnapi_fp16" || backend == "nnapi_fp16_nocpu") {
      base_opts.SetIntraOpNumThreads(threads);
      uint32_t flags = NNAPI_FLAG_USE_NONE;
      if (backend == "nnapi_fp16") flags |= NNAPI_FLAG_USE_FP16;
      if (backend == "nnapi_fp16_nocpu") flags |= (NNAPI_FLAG_USE_FP16 | NNAPI_FLAG_CPU_DISABLED);
      Ort::ThrowOnError(OrtSessionOptionsAppendExecutionProvider_Nnapi(base_opts, flags));
    } else {
      throw runtime_error("unsupported backend: " + backend);
    }

    Ort::AllocatorWithDefaultOptions alloc;
    map<string, Ort::Session> nets;
    auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

    ifstream plan(work_dir + "/" + plan_file);
    if (!plan) throw runtime_error("cannot open plan: " + work_dir + "/" + plan_file);

    string frame, id, net;
    int ndim = 0;
    set<string> seen_nets;
    while (plan >> frame >> id >> net >> ndim) {
      seen_nets.insert(net);
      vector<int64_t> shape(ndim);
      size_t real_elems = 1;
      for (auto& d : shape) {
        plan >> d;
        real_elems *= static_cast<size_t>(d);
      }
      int nout = 0;
      plan >> nout;
      vector<string> out_names(nout);
      vector<const char*> ops;
      for (auto& k : out_names) {
        plan >> k;
        ops.push_back(k.c_str());
      }

      int64_t real_batch = shape[0];
      bool is_static = (shape_mode != "dynamic");
      if (net == "faces_v24" && (shape_mode == "padded" || shape_mode == "padded_small")) {
        shape[0] = pad_faces_batch(real_batch, shape_mode);
      }

      bool fix_this = is_static && (net == "finder_v24" || net == "faces_v24");
      if (backend.rfind("nnapi", 0) == 0) fix_this = true;
      string session_key = net;
      if (fix_this) {
        ostringstream oss;
        oss << net;
        for (auto d : shape) oss << "_" << d;
        session_key = oss.str();
      }

      if (!nets.count(session_key)) {
        auto t0 = Clock::now();
        auto opts = base_opts.Clone();
        if (fix_this) {
          if (net == "finder_v24") {
            Ort::ThrowOnError(Ort::GetApi().AddFreeDimensionOverrideByName(opts, "batch", shape[0]));
            Ort::ThrowOnError(Ort::GetApi().AddFreeDimensionOverrideByName(opts, "height", shape[2]));
            Ort::ThrowOnError(Ort::GetApi().AddFreeDimensionOverrideByName(opts, "width", shape[3]));
          } else if (net == "faces_v24") {
            Ort::ThrowOnError(Ort::GetApi().AddFreeDimensionOverrideByName(opts, "batch", shape[0]));
          }
        }
        string model_path = work_dir + "/" + net;
        if (!model_suffix.empty() && (net == "finder_v24" || net == "faces_v24")) {
          model_path += model_suffix;
        }
        model_path += ".onnx";
        nets.emplace(session_key, Ort::Session(ort_env, model_path.c_str(), opts));
        log << "LOAD " << session_key << " " << ms_since(t0) << endl;
      }

      auto& session = nets.at(session_key);
      auto in_alloc = session.GetInputNameAllocated(0, alloc);
      const char* in_name = in_alloc.get();
      size_t pad_elems = (real_elems / static_cast<size_t>(real_batch)) * static_cast<size_t>(shape[0]);
      vector<float> x(pad_elems, 0.0f);
      ifstream inf(work_dir + "/" + id + ".bin", ios::binary);
      if (!inf.read(reinterpret_cast<char*>(x.data()), static_cast<streamsize>(real_elems * sizeof(float)))) {
        throw runtime_error("read failed: " + id);
      }
      auto v = Ort::Value::CreateTensor<float>(mem, x.data(), x.size(), shape.data(), shape.size());
      auto t0 = Clock::now();
      auto y = session.Run(Ort::RunOptions{nullptr}, &in_name, &v, 1, ops.data(), ops.size());
      double took = ms_since(t0);

      if (net == "faces_v24" && y[0].GetTensorTypeAndShapeInfo().GetElementCount() != static_cast<size_t>(28 * shape[0])) {
        throw runtime_error("faces_v24 batch mismatch");
      }
      log << "RUN " << frame << " " << id << " " << net << " " << took << " cpu=" << sched_getcpu() << endl;

      if (save && frame != "warm") {
        ofstream outf(out_dir + "/" + id + ".raw", ios::binary);
        for (auto& a : y) {
          auto info = a.GetTensorTypeAndShapeInfo();
          size_t wc = (net == "faces_v24") ? static_cast<size_t>(real_batch * 28) : info.GetElementCount();
          outf.write(reinterpret_cast<const char*>(a.GetTensorData<float>()),
                     static_cast<streamsize>(wc * sizeof(float)));
        }
      }
    }
    log << "DONE nets=" << seen_nets.size() << " sessions=" << nets.size() << endl;
    return 0;
  } catch (const exception& e) {
    log << "ERROR " << e.what() << endl;
    return 1;
  }
}
