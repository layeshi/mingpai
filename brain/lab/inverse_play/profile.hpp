#pragma once
#include "consistency.hpp"
namespace mingju::regional::inverse_play {
using PublicFeatures = array<float, 144>;
inline PublicFeatures profile(const array<belief::Input, 27> &x) {
    PublicFeatures y{};
    int i = 0;
    auto add = [&](float q) { y.at(i++) = q; };
    auto &z = x[0];
    int last = -1, low = 0, up = 0, jiang = 0, n = 0, edges = 0, chains = 0;
    for (int j = 0; j < 12; j++) {
        int b = 14 + 13 * j;
        if (!z[b]) {
            i += 10;
            continue;
        }
        int t = std::lround(z[b + 1] * 26);
        int a = std::abs(t % 9 - 4);
        bool same = last >= 0 && last / 9 == t / 9;
        for (float v : {1.f, z[b + 1], float(t % 3 == 1), float(a == 4), a / 4.f, z[b + 8],
                        z[b + 9], z[b + 10], float(same), float(last >= 0 && last < t)})
            add(v);
        low += t < 9;
        up += t >= 18;
        jiang += t % 3 == 1;
        edges += a == 4;
        chains += same && std::abs(t - last) <= 2;
        last = t;
        n++;
    }
    int calls = 0, special = 0, kong = 0, outer = 0;
    for (int t = 0; t < 27; t++) {
        int n = std::lround(x[t][170 + 6 * (t % 9) + 2] * 4);
        if (!n)
            continue;
        calls++;
        special += n == 3 && t % 3 == 1;
        kong += n == 4;
        outer += t % 9 == 0 || t % 9 == 8;
    }
    float scale = 1.f / std::max(1, n);
    for (float v : {z[224],        z[225],         z[229],           z[230],
                    z[231],        z[232],         z[235],           z[236],
                    float(n),      low * scale,    up * scale,       jiang * scale,
                    edges * scale, chains * scale, float(calls),     float(special),
                    float(kong),   float(outer),   float(calls > 0), float(special > 0),
                    float(n > 4),  float(n > 8),   float(calls > 1), float(z[224] < .5f)})
        add(v);
    if (i != 144)
        throw std::logic_error("style width");
    return y;
}
} // namespace mingju::regional::inverse_play
