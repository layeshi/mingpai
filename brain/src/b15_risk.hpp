#pragma once
#include "forecast.hpp"
#include "regional.hpp"
#include <algorithm>
#include <cmath>
namespace mingju::regional::balance {
using Risk = std::array<float, 112>;
inline Risk risk(const View &v, int s, int t) {
    Risk x{};
    auto a = forecastInput(v, s, t);
    std::copy(a.begin(), a.end(), x.begin());
    int pos = 64;
    auto add = [&](float z) { x.at(pos++) = z; };
    auto u = [&](int k) { return 4 - v.hand[k] - v.visible[k]; };
    int m = v.lack[s], suit = t / 9, rank = t % 9;
    int high = 0, after = 0, latest = -1, removed = 0, last = 0, groups = 0, old = 0, near = 0;
    int lack = 0, other = 0, unseen = 0, live = 0, clear = 0;
    for (int k = 0; k < 27; k++) {
        int n = v.discarded[s][k], j = k / 9;
        if (j == m)
            lack += n;
        if (j != m) {
            int age = v.lastTurn[s] - v.lastDiscard[k];
            if (n && v.lastDiscard[k] == v.lastTurn[s])
                latest = k;
            if (n && age < 4)
                near += n;
            if (n && k > t && age >= 4)
                old += n;
            if (n && k > t && j == suit)
                high += n;
            if (n && k < t && j == suit)
                after += n;
            if (n && j != suit)
                other += n;
            if (j == suit) {
                unseen += u(k);
                live += u(k) > 0;
            }
            if (v.lastDiscard[k] > v.lastTurn[s] && j == suit)
                removed++;
        }
        groups += v.exposed[s][k] >= 3;
        last = std::max(last, v.lastDiscard[k]);
    }
    for (int i = 0; i < 4; i++)
        if (i != v.seat && i != s && !v.retired[i]) {
            int r = 0;
            for (int k = 0; k < 27; k++)
                if (k / 9 != v.lack[i])
                    r += v.discarded[i][k];
            clear += r > 0;
        }
    add(high / 6.f);
    add(after / 6.f);
    add(near / 3.f);
    add(old / 6.f);
    add(latest < 0);
    add(latest > t);
    add(latest >= 0 && latest / 9 == suit);
    add(lack / 5.f);
    add(m == suit);
    add(removed / 4.f);
    add(clear / 2.f);
    add(unseen / 20.f);
    add(live / 8.f);
    add(groups >= 3);
    add(groups == 4);
    add(v.visible[t] / 4.f);
    add(v.hand[t] / 4.f);
    add(v.exposed[s][t] != 0);
    add(v.discarded[s][t] > 1);
    add(v.lastDiscard[t] == v.lastTurn[s] && v.lastTurn[s]);
    add(v.lastDiscard[t] == last && last);
    add(other / 6.f);
    add((last - v.lastTurn[s]) / 6.f);
    add(v.retired[s]);
    for (int i = 0; i < 9; i++)
        add(u(suit * 9 + i) / 4.f);
    for (int i = -2; i <= 2; i++) {
        bool valid = rank + i >= 0 && rank + i < 9;
        int k = valid ? t + i : t;
        add(valid ? v.visible[k] / 4.f : -1.f);
        add(valid && v.lastDiscard[k] && v.lastDiscard[k] >= v.lastTurn[s] - 4);
        add(valid && v.discarded[s][k] && v.lastDiscard[k] < v.lastTurn[s] - 4);
    }
    return x;
}
} // namespace mingju::regional::balance
