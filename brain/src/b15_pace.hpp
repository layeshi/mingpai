#pragma once
#include "b15_threat.hpp"
#include <algorithm>
#include <numeric>
#include <stdexcept>
namespace mingju::regional::pace {
using Input = array<float, 128>;
inline bool eligible(const View &v) {
    return v.lack[v.seat] < 0 && v.phase != "START" && !v.fan.total && v.legal.size() > 1 &&
           (v.actor == v.seat || v.phase == "PLAY");
}
inline Input encode(const View &v) {
    Input x{};
    int j = 0;
    auto add = [&](float a) { x.at(j++) = a; };
    float unseen = 0, live = 0, rare = 0, empty = 0, own = 0, held = 0, all = 0, near = 0, edge = 0;
    for (int i = 0; i < 27; i++) {
        int n = 4 - v.hand[i] - v.visible[i];
        unseen += n;
        live += n > 0;
        rare += n == 1;
        empty += n == 0;
        own += v.hand[i];
        held += v.hand[i] != 0;
        all += v.visible[i];
        near += (n == 1 && i % 3 == 1);
        edge += (n > 0 && (i % 9 == 0 || i % 9 == 8));
    }
    int gap = v.actor == v.seat ? 4 : (v.seat + 4 - v.actor) % 4;
    int turns = v.left[0] < gap ? 0 : 1 + (v.left[0] - gap) / 4;
    for (float a : {v.left[0] / 54.f, float(v.actor == v.seat), float(v.phase == "DISCARD"), gap / 4.f,
                    turns / 14.f, v.river.size / 65.f, unseen / 95, live / 27, rare / 12, empty / 12,
                    own / 14, held / 14, all / 108, near / 9, edge / 6, v.packs.size() / 4.f})
        add(a);
    for (int k : {1, 2, 3, 4, 5, 6, 8, 9})
        add(turns >= k);
    for (int k : {1, 2, 4, 8, 12, 16, 24, 32})
        add(v.left[0] >= k);
    for (int i = 1; i <= 3; i++) {
        int s = (v.seat + i) % 4;
        float n = 0, sets = 0, active = 0, repeat = 0, eyes = 0, ends = 0, distinct = 0, blocked = 0,
              high = 0, mid = 0;
        float threat = 0, big = 0, pung = 0, kong = 0, maximum = 0, worst = 0, work = 0, weight = 0;
        int last = -1;
        for (int t = 0; t < 27; t++) {
            int a = v.discarded[s][t], p = v.exposed[s][t], copies = 4 - v.visible[t] - v.hand[t];
            n += a;
            sets += p >= 3;
            active += p;
            repeat += a > 1;
            eyes += a * (t % 3 == 1);
            ends += a * (t % 9 == 0 || t % 9 == 8);
            distinct += a > 0;
            blocked += a * (copies == 0);
            high += p == 4;
            mid += a * (t % 9 >= 2 && t % 9 <= 6);
            if (a && v.lastTurn[s] == v.lastDiscard[t])
                last = t;
            if (!copies && !v.hand[t])
                continue;
            auto q = balance::threat(v, s, t);
            threat += q[0];
            big += q[1];
            pung += q[4];
            kong += q[3];
            maximum = std::max(maximum, q[0]);
            worst = std::max(worst, q[1]);
            work += q[0] * copies;
            weight += q[1] * copies;
        }
        for (float f : {n / 16,
                        sets / 4,
                        active / 12,
                        repeat / 6,
                        eyes / 6,
                        ends / 6,
                        distinct / 16,
                        blocked / 6,
                        high / 4,
                        mid / 9,
                        threat,
                        big,
                        pung,
                        kong,
                        maximum,
                        worst,
                        work,
                        weight,
                        float(last < 0),
                        last / 26.f,
                        float(last >= 0 && last % 3 == 1),
                        float(last >= 0 && (last % 9 == 0 || last % 9 == 8)),
                        float(v.lastTurn[s] > 0 && v.lastTurn[s] + 3 >= v.river.size),
                        float(v.lastTurn[s] > 0 ? v.river.size - v.lastTurn[s] : 0) / 12})
            add(f);
        int found = 0;
        for (int k = v.river.size - 1; k >= 0 && found < 4; k--) {
            int tile = v.river.tile[k];
            if (tile / 27 != s)
                continue;
            ++found;
            add((tile % 27) / 26.f);
            add(v.visible[tile % 27] / 4.f);
        }
        while (found++ < 4) {
            add(-1);
            add(-1);
        }
    }
    if (j != 128)
        throw std::logic_error("pace input");
    return x;
}
} // namespace mingju::regional::pace
