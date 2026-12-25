#pragma once
#include "b15_threat.hpp"
#include <stdexcept>
namespace mingju::regional::balance {
using Joint = array<float, 192>;
inline Joint joint(const View &v, int t) {
    Joint x{};
    int slot = 0;
    auto add = [&](float z) { x.at(slot++) = z; };
    int suit = t / 9;
    for (int step = 1; step <= 3; step++) {
        int s = (v.seat + step) % 4;
        bool active = !v.retired[s], live = active && v.lack[s] != suit;
        auto y = live ? threat(v, s, t) : std::array<float, 8>{};
        for (float z : y)
            add(z);
        add(active);
        add(live);
        add(v.lack[s] == suit);
        int n = 0, normal = 0, off = 0, inside = 0, exposed = 0, same = 0, rest = 0;
        int older = 0, later = 0, mid = 0, near = 0, prior = 0;
        for (int k = 0; k < 27; k++) {
            int d = v.discarded[s][k], p = v.exposed[s][k];
            n += d;
            normal += d * (k / 9 != v.lack[s]);
            exposed += p;
            same += p * (k / 9 == suit);
            rest += p * (k / 9 != suit);
            if (k / 9 != suit) {
                off += d;
                continue;
            }
            inside += d;
            if (k < t)
                older += d;
            if (k > t)
                later += d;
            if (k % 9 >= 2 && k % 9 <= 6)
                mid += d;
            if (std::abs(k - t) <= 2)
                near += d;
            if (v.lastDiscard[k] > v.lastTurn[s])
                prior++;
        }
        for (float z : {n / 15.f, normal / 12.f, off / 9.f, inside / 7.f, exposed / 12.f, same / 12.f,
                        rest / 12.f, older / 5.f, later / 5.f, mid / 5.f, near / 5.f, prior / 4.f})
            add(z);
        for (int k = 0; k < 9; k++) {
            int tile = suit * 9 + k;
            add((4 - v.hand[tile] - v.visible[tile]) / 4.f);
            add(v.discarded[s][tile] / 3.f);
            add(v.lastDiscard[tile] > 0 && v.lastDiscard[tile] >= v.lastTurn[s]);
        }
        int count = 0, last = -1, seen = 30, passed = 30, high = 0, low = 0, normalLast = -1;
        for (int i = v.river.size - 1; i >= 0; i--) {
            int actor = v.river.tile[i] / 27, k = v.river.tile[i] % 27;
            if (actor != s) {
                if (t == k)
                    passed = std::min(passed, count);
                continue;
            }
            if (last < 0)
                last = k;
            if (normalLast < 0 && k / 9 != v.lack[s])
                normalLast = k;
            if (k == t)
                seen = std::min(seen, count);
            if (count < 4) {
                high += k > t;
                low += k < t;
            }
            count++;
        }
        add(last < 0);
        add(last >= 0 && last / 9 == suit);
        add(normalLast > t);
        add(last == t);
        add(seen / 30.f);
        add(passed / 30.f);
        add(passed == 0);
        add(passed <= 1);
        add(high / 4.f);
        add(low / 4.f);
    }
    add(v.left[0] / 56.f);
    add(t / 26.f);
    add(std::abs(t % 9 - 4) / 4.f);
    add(t % 3 == 1);
    add(v.hand[t] / 4.f);
    add(v.visible[t] / 4.f);
    add(v.previousLiability > 0);
    add(v.exchanged.sent[t] / 3.f);
    add(v.exchanged.received[t] / 3.f);
    add(v.lack[v.seat] == suit);
    add(v.phase == "DISCARD");
    add(v.river.size / 80.f);
    if (slot != 192)
        throw std::logic_error("joint input length");
    return x;
}
} // namespace mingju::regional::balance
