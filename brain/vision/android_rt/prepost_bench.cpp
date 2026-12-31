// Standalone ARM64 C++ benchmark for non-NN vision pipeline stages on Android:
// 1) Bilinear resize + BGR->RGB float32 normalization (1280x720 -> 1024x576 and 768x432)
// 2) Heatmap threshold + 3x3 NMS peak extraction + quad corner decode (144x256 and 108x192)
// 3) 48x48 bilinear quad rectification + BGR->RGB float32 normalization for N=15 tiles
// No external dependencies (pure C++17, compiled with -O3 -march=armv8.2-a+dotprod).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using Clock = std::chrono::steady_clock;

static double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

static void resize_norm_bgr(const uint8_t* src, int sw, int sh,
                            float* dst_chw, int dw, int dh) {
    const float sx = static_cast<float>(sw) / dw;
    const float sy = static_cast<float>(sh) / dh;
    const int plane = dw * dh;
    float* r_out = dst_chw;
    float* g_out = dst_chw + plane;
    float* b_out = dst_chw + 2 * plane;
    const float inv255 = 1.0f / 255.0f;
    for (int y = 0; y < dh; ++y) {
        float fy = (y + 0.5f) * sy - 0.5f;
        int y0 = std::clamp(static_cast<int>(std::floor(fy)), 0, sh - 1);
        int y1 = std::min(y0 + 1, sh - 1);
        float wy = fy - y0;
        float wy0 = 1.0f - wy;
        const uint8_t* row0 = src + y0 * sw * 3;
        const uint8_t* row1 = src + y1 * sw * 3;
        int base = y * dw;
        for (int x = 0; x < dw; ++x) {
            float fx = (x + 0.5f) * sx - 0.5f;
            int x0 = std::clamp(static_cast<int>(std::floor(fx)), 0, sw - 1);
            int x1 = std::min(x0 + 1, sw - 1);
            float wx = fx - x0;
            float wx0 = 1.0f - wx;
            float w00 = wy0 * wx0, w01 = wy0 * wx, w10 = wy * wx0, w11 = wy * wx;
            const uint8_t* p00 = row0 + x0 * 3;
            const uint8_t* p01 = row0 + x1 * 3;
            const uint8_t* p10 = row1 + x0 * 3;
            const uint8_t* p11 = row1 + x1 * 3;
            float b = w00 * p00[0] + w01 * p01[0] + w10 * p10[0] + w11 * p11[0];
            float g = w00 * p00[1] + w01 * p01[1] + w10 * p10[1] + w11 * p11[1];
            float r = w00 * p00[2] + w01 * p01[2] + w10 * p10[2] + w11 * p11[2];
            int idx = base + x;
            b_out[idx] = b * inv255;
            g_out[idx] = g * inv255;
            r_out[idx] = r * inv255;
        }
    }
}

struct Det {
    float score;
    float back;
    float q[8];
};

static int decode_heatmap(const float* out_chw, int hm_h, int hm_w, float thresh, std::vector<Det>& dets) {
    dets.clear();
    const int plane = hm_h * hm_w;
    const float* score_p = out_chw;
    const float* back_p = out_chw + plane;
    for (int y = 1; y < hm_h - 1; ++y) {
        const float* r_up = score_p + (y - 1) * hm_w;
        const float* r_mid = score_p + y * hm_w;
        const float* r_dn = score_p + (y + 1) * hm_w;
        for (int x = 1; x < hm_w - 1; ++x) {
            float s = r_mid[x];
            if (s < thresh) continue;
            if (s >= r_up[x - 1] && s >= r_up[x] && s >= r_up[x + 1] &&
                s >= r_mid[x - 1] && s >= r_mid[x + 1] &&
                s >= r_dn[x - 1] && s >= r_dn[x] && s >= r_dn[x + 1]) {
                int idx = y * hm_w + x;
                Det d;
                d.score = 1.0f / (1.0f + std::exp(-s));
                d.back = 1.0f / (1.0f + std::exp(-back_p[idx]));
                for (int k = 0; k < 8; ++k) {
                    d.q[k] = out_chw[(2 + k) * plane + idx];
                }
                dets.push_back(d);
            }
        }
    }
    return static_cast<int>(dets.size());
}

static void warp_crops_48(const uint8_t* src, int sw, int sh, int n_crops, float* dst_nchw) {
    const float inv255 = 1.0f / 255.0f;
    const int crop_plane = 48 * 48;
    for (int c = 0; c < n_crops; ++c) {
        // Representative perspective-like affine per tile across table
        float ox = 120.0f + (c % 8) * 110.0f;
        float oy = 160.0f + (c / 8) * 180.0f;
        float a00 = 0.85f, a01 = 0.12f, a10 = -0.10f, a11 = 1.05f;
        float* base = dst_nchw + c * 3 * crop_plane;
        float* b_out = base;
        float* g_out = base + crop_plane;
        float* r_out = base + 2 * crop_plane;
        for (int y = 0; y < 48; ++y) {
            for (int x = 0; x < 48; ++x) {
                float sx = ox + a00 * x + a01 * y;
                float sy = oy + a10 * x + a11 * y;
                int x0 = std::clamp(static_cast<int>(sx), 0, sw - 2);
                int y0 = std::clamp(static_cast<int>(sy), 0, sh - 2);
                float fx = sx - x0, fy = sy - y0;
                float w00 = (1.0f - fy) * (1.0f - fx), w01 = (1.0f - fy) * fx;
                float w10 = fy * (1.0f - fx), w11 = fy * fx;
                const uint8_t* p00 = src + (y0 * sw + x0) * 3;
                const uint8_t* p01 = p00 + 3;
                const uint8_t* p10 = p00 + sw * 3;
                const uint8_t* p11 = p10 + 3;
                int idx = y * 48 + x;
                b_out[idx] = (w00 * p00[0] + w01 * p01[0] + w10 * p10[0] + w11 * p11[0]) * inv255;
                g_out[idx] = (w00 * p00[1] + w01 * p01[1] + w10 * p10[1] + w11 * p11[1]) * inv255;
                r_out[idx] = (w00 * p00[2] + w01 * p01[2] + w10 * p10[2] + w11 * p11[2]) * inv255;
            }
        }
    }
}

static void bench(const char* label, int sw, int sh, int dw, int dh, int n_crops, int iters) {
    std::vector<uint8_t> img(sw * sh * 3, 128);
    for (size_t i = 0; i < img.size(); ++i) img[i] = static_cast<uint8_t>((i * 37) & 255);
    std::vector<float> fdr_in(3 * dw * dh);
    int hm_w = dw / 4, hm_h = dh / 4;
    std::vector<float> hm(10 * hm_h * hm_w, -3.0f);
    // Plant 65 synthetic peaks (typical table tile count)
    for (int k = 0; k < 65; ++k) {
        int y = 4 + (k * 7) % (hm_h - 8);
        int x = 4 + (k * 13) % (hm_w - 8);
        hm[y * hm_w + x] = 2.5f;
    }
    std::vector<Det> dets;
    dets.reserve(128);
    std::vector<float> crops(n_crops * 3 * 48 * 48);

    // Warmup
    resize_norm_bgr(img.data(), sw, sh, fdr_in.data(), dw, dh);
    decode_heatmap(hm.data(), hm_h, hm_w, 0.0f, dets);
    warp_crops_48(img.data(), sw, sh, n_crops, crops.data());

    std::vector<double> t_res, t_dec, t_wrp;
    int last_det = 0;
    for (int i = 0; i < iters; ++i) {
        auto t0 = Clock::now();
        resize_norm_bgr(img.data(), sw, sh, fdr_in.data(), dw, dh);
        auto t1 = Clock::now();
        last_det = decode_heatmap(hm.data(), hm_h, hm_w, 0.0f, dets);
        auto t2 = Clock::now();
        warp_crops_48(img.data(), sw, sh, n_crops, crops.data());
        auto t3 = Clock::now();
        t_res.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        t_dec.push_back(std::chrono::duration<double, std::milli>(t2 - t1).count());
        t_wrp.push_back(std::chrono::duration<double, std::milli>(t3 - t2).count());
    }
    auto avg = [](const std::vector<double>& v) {
        double s = 0; for (double x : v) s += x; return s / v.size();
    };
    double a_r = avg(t_res), a_d = avg(t_dec), a_w = avg(t_wrp);
    std::printf("%s: resize=%.2fms decode=%.2fms(n=%d) warp(%d)=%.2fms total=%.2fms\n",
                label, a_r, a_d, last_det, n_crops, a_w, a_r + a_d + a_w);
}

int main() {
    bench("1280x720->1024x576_16crops", 1280, 720, 1024, 576, 16, 40);
    bench("1280x720->768x432_16crops ", 1280, 720, 768, 432, 16, 40);
    return 0;
}
