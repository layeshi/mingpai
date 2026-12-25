#pragma once
#include "../../src/b15_trace_rank.hpp"
#include "../../src/b15_plans.hpp"
namespace mingju::regional::tablemodel {
using Token = array<float, 48>;
using Observation = array<array<Token, 27>, 3>;
// Every axis is relative to one observer. No other view is available here.
inline Observation encode(const View &v) {
    if (v.lack[v.seat] >= 0 || v.actor != v.seat || (v.phase != "DRAW" && v.phase != "DISCARD"))
        throw std::logic_error("not a discard decision");
    Observation a{};
    plans::Supply pool(v);
    for (int r = 0; r < 3; r++) {
        int s = (v.seat + 1 + r) % 4;
        int shown = std::accumulate(v.exposed[s].begin(), v.exposed[s].end(), 0);
        for (int t = 0; t < 27; t++) {
            auto &x = a[r][t];
            int j = 0;
            auto add = [&](float z) { x.at(j++) = z; };
            for (int i = 0; i < 5; i++)
                add(pool.n[t] == i);
            for (int i = 0; i < 5; i++)
                add(v.hand[t] == i);
            int same = 0, low = 0, high = 0, age = 20, passed = 20, count = 0, last = -1, previous = -1;
            for (int k = v.river.size - 1; k >= 0; k--) {
                int seat = v.river.tile[k] / 27, u = v.river.tile[k] % 27;
                if (seat != s) {
                    if (u == t)
                        passed = std::min(passed, count);
                    continue;
                }
                if (count == 0)
                    last = u;
                if (count == 1)
                    previous = u;
                same += u / 9 == t / 9;
                if (count < 4) {
                    low += u < t;
                    high += u > t;
                }
                if (t == u)
                    age = std::min(age, count);
                count++;
            }
            for (float q : {t / 26.f,
                            float(t % 3 == 1),
                            float(t % 9 == 0 || t % 9 == 8),
                            float(t / 9 == 0),
                            float(t / 9 == 1),
                            float(r == 0),
                            float(r == 1),
                            float(v.phase == "DISCARD"),
                            v.left[0] / 54.f,
                            v.river.size / 54.f,
                            v.discarded[s][t] / 4.f,
                            v.exposed[s][t] / 4.f,
                            v.visible[t] / 4.f,
                            v.discarded[v.seat][t] / 4.f,
                            shown / 12.f,
                            count / 14.f,
                            age / 20.f,
                            passed / 20.f,
                            float(passed == 0),
                            float(age == 0),
                            same / 8.f,
                            low / 4.f,
                            high / 4.f,
                            last / 26.f,
                            previous / 26.f,
                            float(last == t),
                            float(previous == t),
                            float(last >= 0 && last / 9 == t / 9),
                            pool.draw[t],
                            pool.give[t]})
                add(q);
            auto row = trace::encode(v, s, t);
            auto y = balance::utility<256>(row, trace::csTraceAdjust);
            for (int k = 0; k < 2; k++) {
                float p = std::clamp(row[k], 1.e-7f, 1.f - 1.e-7f);
                float direct = 1.f / (1 + std::exp(-y[k] - std::log(p / (1 - p))));
                float joint = 1.f / ((1 + std::exp(-y[k + 2])) * (1 + std::exp(-y[k + 4])));
                add((direct + joint) * .5f);
            }
            add(1.f / (1 + std::exp(-y[2])));
            add(1.f / (1 + std::exp(-y[3])));
            add(3 * y[6]);
            add(y[7]);
            add(pool.n[t]);
            add(v.hand[t]);
            if (j != 48)
                throw std::logic_error("feature count");
        }
    }
    return a;
}
} // namespace mingju::regional::tablemodel
