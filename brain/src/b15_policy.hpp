#pragma once
#include "b15_pairs.hpp"
#include "b15_history_eval.hpp"
#include <stdexcept>
namespace mingju::regional::balance {
// Frozen midpoint of the first Sichuan full-game training. This is shared
// by the training generator and the policy that interprets its predictions.
inline constexpr Balance teacherPolicy() {
    return {100, 100, 70, 350, 160, 3002, 5,   15,  8,  38, 44, 3,
            0,   24,  29, 1,   23,  9,    -14, -10, -4, 3,  40, -11};
}
// An action evaluated by the current teacher, before observing any opponent reply.
using PolicyFeatures = std::array<float, 256>;
struct Proposal {
    string op;
    PolicyFeatures x;
    int discard = -1;
};
inline PolicyFeatures policyInput(const Board &b, const Action &a, const Features &x,
                                  const array<float, 8> &y, float value) {
    PolicyFeatures z{};
    auto &v = b.v;
    int j = 0;
    auto add = [&](float q) { z.at(j++) = q; };
    for (float q : y)
        add(q);
    add(value);
    add(a.score);
    for (int k = 0; k < 178; k++)
        add(x[k]);
    auto next = a.t >= 0 ? updatedRisk(v, a.t, true) : array<float, 5>{};
    for (float q : next)
        add(q);
    float turns = float(v.left[0]) / (b.active + 1);
    float end = 1.f / (1.f + .35f * turns * turns);
    float readyScore = a.op == "HU" ? 0 : ready(a.h, a.p, b.m);
    float stock = 0, risk = 0, big = 0, force = 0, lock = 0, waits = 0, open = 0;
    float safe = 0, mate = 0, quad = 0, pure = 0, given = 0, other = 0;
    for (int t = 0; t < 27; t++) {
        auto &d = b.odds[t];
        if (t / 9 == b.m) {
            stock += d.stock;
            risk += d.stock * d.risk;
            big += d.stock * (d.big + 2 * d.pure);
        }
        if (!a.h[t])
            continue;
        safe += d.risk < .01f;
        force += d.risk > .08f;
        if (a.h[t] == 2)
            mate += d.give + .3f * d.stock;
        if (a.h[t] == 3)
            quad += d.give + 2 * d.stock;
        if (a.h[t] == 1)
            given += d.give;
        if (v.exchanged.sent[t])
            other += d.risk;
    }
    for (auto &p : a.p)
        if (p.type == 2)
            open += b.odds[p.tile].stock * b.active;
    if (readyScore > 0) {
        auto h = a.h;
        for (int t = 0; t < 27; t++) {
            if (!b.unseen(t))
                continue;
            ++h[t];
            int pay = points(h, a.p, b.m);
            --h[t];
            if (!pay)
                continue;
            auto &d = b.odds[t];
            waits += d.give + d.stock;
            pure += pay >= 2 ? d.give + d.stock : 0.f;
            lock += pay * (d.give + b.active * d.stock);
        }
    }
    float paid = v.previousLiability > 0;
    float pong = a.op == "PENG", win = a.op == "HU";
    for (float q :
         {stock, risk, big, force / 5, safe / 5, mate, quad, given, open, other, waits, pure, lock,
          readyScore / 4, readyScore * end, readyScore > 0 ? end : 0.f, paid, end, b.active / 3.f})
        add(q);
    for (float q : {end, paid, b.active / 3.f, v.left[0] / 56.f})
        for (float k : {y[0], y[1], y[2], y[3], y[4], y[5], y[6], next[0], pong, win, lock})
            add(k * q);
    if (j != 256)
        throw std::logic_error("policy feature count");
    return z;
}
inline constexpr Balance continuation() {
    return {100, 100, 70, 350, 160, 4300, 69, 51, 32, 7, -7, -9,
            17,  1,   22, 6,   -8,  4,    12, 57, 54, 6, 26, 53};
}
Decision continued(const View &, vector<Proposal> &);
Decision proposals(const View &, const Balance &, vector<Proposal> &);
} // namespace mingju::regional::balance
