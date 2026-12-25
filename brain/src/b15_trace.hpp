#pragma once
#include "b15_threat.hpp"
#include <stdexcept>
namespace mingju::regional::trace {
using Row = array<float, 256>;
inline Row encode(const View &v, int s, int t) {
    Row x{};
    int j = 0;
    auto add = [&](float z) { x.at(j++) = z; };
    auto old = balance::threat(v, s, t);
    for (float a : old)
        add(a);
    for (int i = 0; i < 6; i++)
        add(std::log(std::max(old[i], 1.e-7f)) * .125f);
    auto available = [&](int k) { return 4 - v.hand[k] - v.visible[k]; };
    int calls = 0, all = 0, after = -1, offered = -1, repeated = 0, highest = -1, lowest = 28;
    int age = 0;
    for (int i = v.river.size - 1; i >= 0; i--) {
        int k = v.river.tile[i] % 27, a = v.river.tile[i] / 27;
        if (a != s) {
            if (k == t && offered < 0)
                offered = all;
            continue;
        }
        bool skip = i > 0 && ((v.river.tile[i - 1] / 27 + 1) % 4 != s);
        bool same = k / 9 == t / 9;
        int d = same ? std::abs(k - t) : 9;
        if (all < 12) {
            for (float z : {1.f, k / 26.f, float(k == t), float(k < t), float(same), float(d == 1),
                            float(d == 2), float(k % 3 == 1), float(skip), float(v.discarded[a][k] > 1),
                            float(available(k)) / 4, float(v.river.size - i - 1) / 54,
                            (all ? float(age - i) : float(v.river.size - i)) / 10})
                add(z);
        }
        if (k == t && after < 0)
            after = all;
        age = i;
        highest = std::max(highest, k);
        lowest = std::min(lowest, k);
        ++all;
        calls += skip;
        repeated += v.discarded[s][k] > 1;
    }
    while (j < 170)
        add(0);
    for (int k = 0; k < 9; k++) {
        int a = t / 9 * 9 + k;
        for (float z :
             {float(available(a)) / 4, float(v.discarded[s][a]) / 3, float(v.exposed[s][a]) / 4,
              float(v.lastDiscard[a] > v.lastTurn[s]), float(v.hand[a]) / 4, float(a == t)})
            add(z);
    }
    int shown = 0;
    for (int k = 0; k < 27; k++)
        shown += v.exposed[s][k];
    for (float z : {v.left[0] / 54.f,
                    v.river.size / 64.f,
                    t / 26.f,
                    float(t % 3 == 1),
                    float(t % 9 == 0 || t % 9 == 8),
                    all / 15.f,
                    calls / 4.f,
                    repeated / 6.f,
                    shown / 12.f,
                    float(shown >= 9),
                    float(shown >= 12),
                    highest / 26.f,
                    lowest / 26.f,
                    float(offered == 0),
                    float(offered == 1),
                    float(offered < 0),
                    float(after == 0),
                    float(after == 1),
                    float(after < 0),
                    float(v.phase == "DISCARD")})
        add(z);
    for (int i = 0; i < 3; i++) {
        int u = 0, d = 0, e = 0, n = 0;
        for (int k = i * 9; k < i * 9 + 9; k++) {
            u += available(k);
            d += v.discarded[s][k];
            e += v.exposed[s][k];
            n += available(k) == 0;
        }
        add(u / 24.f);
        add(d / 8.f);
        add(e / 12.f);
        add(n / 9.f);
    }
    if (j != 256)
        throw std::logic_error("trace input size");
    return x;
}
} // namespace mingju::regional::trace
