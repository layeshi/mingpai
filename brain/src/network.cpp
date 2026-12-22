#include "network.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <map>
#include <sstream>
#if defined(__ANDROID__) && defined(__aarch64__)
#include <arm_neon.h>
#endif
#ifdef __APPLE__
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#endif

namespace mingju::mcr {
namespace {
template <class T> vector<T> read(std::ifstream &f, int n) {
    vector<T> x(n);
    if (!f.read(reinterpret_cast<char *>(x.data()), n * sizeof(T)))
        throw std::runtime_error("model truncated");
    return x;
}
int col(int t) {
    if (t < 0 || t >= 34) throw std::invalid_argument("tile");
    return t < 9 || t >= 27 ? t : t < 18 ? t + 9 : t - 9;
}
void relu(vector<float> &x) {
    for (auto &v : x)
        v = std::max(v, 0.f);
}
} // namespace
Network::Network(const string &path) {
    std::ifstream f(path, std::ios::binary);
    char head[8];
    if (!f.read(head, 8) || string(head, 8) != "MCR235v1") throw std::runtime_error("model version");
    int bits = f.get();
    if (bits != 16 && bits != 8) throw std::runtime_error("precision");
    for (int i = 0; i < 83; i++) {
        int width = i == 0 ? 38 * 9 : i <= 80 ? 128 * 9 : i == 81 ? 4608 : 512;
        int rows = i <= 80 ? 128 : i == 81 ? 512 : 235;
        Layer l{width, rows, vector<float>(width * rows), read<float>(f, rows)};
        if (bits == 16) {
            auto w = read<_Float16>(f, width * rows);
            std::copy(w.begin(), w.end(), l.weights.begin());
        } else {
            auto scale = read<float>(f, rows);
            auto w = read<int8_t>(f, width * rows);
            for (int j = 0; j < width * rows; j++)
                l.weights[j] = scale[j / width] * w[j];
        }
        layers.push_back(std::move(l));
    }
    if (f.peek() != EOF) throw std::runtime_error("model length");
}
vector<float> Network::Layer::forward(const vector<float> &input, bool conv) const {
    int n = conv ? 36 : 1;
    vector<float> cols, out(rows * n);
    if (conv) {
        cols.resize(width * n);
        for (int k = 0; k < width; k++)
            for (int p = 0; p < 36; p++) {
                int y = p / 9 + k % 9 / 3 - 1, x = p % 9 + k % 3 - 1;
                if (y >= 0 && y < 4 && x >= 0 && x < 9) cols[k * n + p] = input[k / 9 * 36 + y * 9 + x];
            }
    }
    auto x = conv ? cols.data() : input.data();
#ifdef __APPLE__
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, rows, n, width, 1, weights.data(), width, x,
                n, 0, out.data(), n);
#else
#if defined(__ANDROID__) && defined(__aarch64__)
    // Four output channels share three blocks of four adjacent board positions.
    if (conv) {
        for (int i = 0; i < rows; i += 4)
            for (int p = 0; p < 36; p += 12) {
                float32x4_t acc[4][3]{};
                for (int j = 0; j < width; j++) {
                    const auto *in = x + j * 36 + p;
                    auto a = vld1q_f32(in), b = vld1q_f32(in + 4), c = vld1q_f32(in + 8);
                    for (int r = 0; r < 4; r++) {
                        float w = weights[(i + r) * width + j];
                        acc[r][0] = vfmaq_n_f32(acc[r][0], a, w);
                        acc[r][1] = vfmaq_n_f32(acc[r][1], b, w);
                        acc[r][2] = vfmaq_n_f32(acc[r][2], c, w);
                    }
                }
                for (int r = 0; r < 4; r++)
                    for (int k = 0; k < 3; k++)
                        vst1q_f32(&out[(i + r) * 36 + p + 4 * k], acc[r][k]);
            }
    } else
#endif
        for (int i = 0; i < rows; i++) {
            float *y = out.data() + i * n;
            for (int j = 0; j < width; j++) {
                float a = weights[i * width + j];
                if (conv) {
                    for (int k = 0; k < 36; k++)
                        y[k] += a * x[j * 36 + k];
                } else
                    y[0] += a * x[j];
            }
        }
#endif
    for (int i = 0; i < rows * n; i++)
        out[i] += bias[i / n];
    return out;
}
vector<float> Network::logits(vector<float> x, Clock::time_point until) const {
    if (x.size() != 38 * 36) throw std::invalid_argument("features");
    x = layers[0].forward(x, true);
    relu(x);
    for (int i = 1; i <= 80; i += 2) {
        if (Clock::now() >= until) throw std::runtime_error("deadline");
        auto y = layers[i].forward(x, true);
        relu(y);
        y = layers[i + 1].forward(y, true);
        for (size_t j = 0; j < x.size(); j++)
            x[j] += y[j];
        relu(x);
    }
    x = layers[81].forward(x, false);
    relu(x);
    return layers[82].forward(x, false);
}
vector<float> features(const View &v) {
    vector<float> x(38 * 36);
    x[27 + v.seat] = x[36 + 27 + v.wind] = 1;
    auto put = [&](int r, const Counts &h) {
        for (int t = 0; t < 34; t++) {
            if (h[t] < 0 || h[t] > 4) throw std::invalid_argument("feature count");
            for (int i = 0; i < h[t]; i++)
                x[(r + i) * 36 + col(t)] = 1;
        }
    };
    put(2, v.hand);
    for (int i = 0; i < 4; i++) {
        put(6 + 4 * i, v.discarded[(v.seat + i) % 4]);
        put(22 + 4 * i, v.exposed[(v.seat + i) % 4]);
    }
    return x;
}
int actionId(const View &v, const string &a) {
    if (a == "PASS") return 0;
    if (a == "HU") return 1;
    if (a == "GANG") return 133 + col(v.tile);
    std::istringstream in(a);
    string op, t;
    in >> op >> t;
    if (op == "PENG") return 99 + col(v.tile);
    int c = col(parse(t));
    if (op == "PLAY") return 2 + c;
    if (op == "GANG") return 167 + c;
    if (op == "BUGANG") return 201 + c;
    if (op == "CHI" && c < 27 && c % 9 >= 1 && c % 9 <= 7 && std::abs(parse(t) - v.tile) <= 1)
        return 36 + 21 * (c / 9) + 3 * (c % 9 - 1) + 1 + v.tile - parse(t);
    throw std::invalid_argument("action");
}
Decision predict(const View &v, const vector<Network> &nets, Clock::time_point until) {
    if (nets.empty() || v.legal.empty()) throw std::invalid_argument("no model or actions");
    std::map<int, vector<string>> groups;
    for (auto &a : v.legal)
        groups[actionId(v, a)].push_back(a);
    auto select = [&](const View &obs, const auto &groups) {
        array<double, 235> sum{};
        for (auto &net : nets) {
            auto z = net.logits(features(obs), until);
            double m = -INFINITY, d = 0;
            for (auto &g : groups) {
                double value = z.at(g.first);
                if (!std::isfinite(value)) throw std::runtime_error("nonfinite");
                m = std::max(m, value);
            }
            for (auto &g : groups)
                d += std::exp(z[g.first] - m);
            for (auto &g : groups)
                sum[g.first] += std::exp(z[g.first] - m) / d;
        }
        return int(std::max_element(sum.begin(), sum.end()) - sum.begin());
    };
    int id = select(v, groups);
    auto &options = groups.at(id);
    string a = options.front();
    // A call and the following discard are separate neural decisions.
    if (options.size() > 1) {
        View after = v;
        auto take = [&](int t) {
            --after.hand[t];
            ++after.exposed[v.seat][t];
        };
        ++after.hand[v.tile];
        if (a.find("CHI ") == 0) {
            int mid = parse(a.substr(4, 2));
            for (int i = mid - 1; i <= mid + 1; i++)
                take(i);
        } else
            for (int i = 0; i < 3; i++)
                take(v.tile);
        std::map<int, string> plays;
        for (auto &opt : options)
            plays[2 + col(parse(opt.substr(opt.size() - 2)))] = opt;
        a = plays.at(select(after, plays));
    }
    if (Clock::now() >= until) throw std::runtime_error("deadline");
    return {a, "kdens3 id=" + std::to_string(id)};
}
} // namespace mingju::mcr
