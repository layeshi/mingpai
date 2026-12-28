#pragma once
#include "../../src/b15_trace_rank.hpp"
namespace mingju::regional::belief {
using Input = array<float, 272>;
struct Public {
    array<int, 27> unseen{};
    array<int, 3> slots{};
    int remaining = 0;
    int status = 0;
    explicit Public(const View &v) {
        if (v.lack[v.seat] >= 0 || v.seat != v.actor || (v.phase != "DRAW" && v.phase != "DISCARD")) {
            status = 1;
            return;
        }
        remaining = v.left[0] + (v.gold ? 0 : 2);
        int total = 0, required = remaining;
        for (int t = 0; t < 27; t++) {
            unseen[t] = 4 - v.visible[t] - v.hand[t];
            if (unseen[t] < 0 || unseen[t] > 4)
                throw std::logic_error("public tile total");
            total += unseen[t];
        }
        for (int k = 0; k < 3; k++) {
            int s = (v.seat + k + 1) % 4;
            int n = 13;
            for (int t = 0; t < 27; t++)
                if (v.exposed[s][t]) {
                    if (v.exposed[s][t] < 3 || v.exposed[s][t] > 4) {
                        status = 2;
                        return;
                    }
                    n -= 3;
                }
            if (n < 1) {
                status = 2;
                return;
            }
            slots[k] = n;
            required += n;
        }
        if (total != required)
            status = 3;
    }
    Input encode(const View &v, int relative, int t) const {
        if (status)
            throw std::logic_error("incomplete public counts");
        int s = (v.seat + relative + 1) % 4;
        auto traceRow = trace::encode(v, s, t);
        auto extra = balance::utility<256>(traceRow, trace::csTraceAdjust);
        Input x{};
        std::copy(traceRow.begin(), traceRow.end(), x.begin());
        int j = 256;
        int total = remaining + slots[0] + slots[1] + slots[2];
        auto add = [&](float z) { x.at(j++) = z; };
        for (float z : {extra[6], extra[7], slots[relative] / 13.f, float(slots[relative]) / total,
                        float(remaining) / total, unseen[t] / 4.f, v.hand[t] / 4.f, v.visible[t] / 4.f,
                        float(relative == 0), float(relative == 1), float(s == 0), float(t % 3 == 1),
                        float(t / 9 == 0), float(t / 9 == 1), float(v.lastDiscard[t] > v.lastTurn[s]),
                        float(v.exposed[s][t] > 0)})
            add(z);
        if (j != 272)
            throw std::logic_error("input length");
        return x;
    }
};
} // namespace mingju::regional::belief
