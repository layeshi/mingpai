#pragma once
#include "b15_pairs.hpp"
#include "b15_dual.hpp"
#include "b15_history_eval.hpp"
#include <numeric>
namespace mingju::regional::adapt {
#include "scDual.inc"
#include "scPairs.inc"
// Individual terms preserve units so they can be combined with separate
// defensive objectives. They are action-ranking estimates, not odds.
struct Evaluation {
    array<float, 8> linear{}, neural{}, mean{};
    float base = 0;
    balance::Features x{};
};
inline Evaluation fromFeatures(const balance::Features &x) {
    Evaluation e;
    e.x = x;
    e.neural = balance::utility<178>(e.x, scDual);
    for (int i = 0; i < 8; i++) {
        e.linear[i] = std::inner_product(e.x.begin(), e.x.end(), scPairs[0][i], 0.f);
        e.mean[i] = .6f * e.linear[i] + .4f * e.neural[i];
    }
    e.base = e.mean[0] + .6f * e.mean[1] + e.mean[2] - 3.3f * e.mean[3];
    return e;
}
inline Evaluation evaluate(const balance::Board &b, const balance::Action &o) {
    return fromFeatures(b.features(o));
}
using Input = array<float, 208>;
inline Input profile(const balance::Board &board, const balance::Action &o, const Evaluation &e) {
    auto &v = board.v;
    Input row{};
    int j = 0;
    auto add = [&](float z) { row.at(j++) = z; };
    auto z = o.t < 0 ? array<float, 5>{} : balance::updatedRisk(v, o.t);
    for (auto q : e.linear)
        add(q);
    for (auto q : e.neural)
        add(q);
    for (auto q : z)
        add(q);
    add(e.base);
    add(o.score);
    bool pass = o.op == "PASS", hu = o.op == "HU", peng = o.op == "PENG";
    float late = v.left[0] / 56.f;
    float danger = 0, score = 0, forced = 0, own = 0, weight = 0, same = 0;
    float offers = 0, pairs = 0, face = 0, recent = 0;
    int minwait = 0;
    for (int i = 0; i < 27; i++) {
        auto &d = board.odds[i];
        danger += d.risk;
        score += d.risk + d.big + 2 * d.pure;
        if (i / 9 == board.m) {
            forced += d.stock * d.risk;
            weight += d.stock;
        }
        if (o.h[i])
            own += d.risk;
        if (o.h[i] == 2) {
            offers += d.give;
            pairs += d.stock;
        }
        if (o.h[i] == 1)
            face += d.stock;
        if (o.h[i] && v.lastDiscard[i] >= v.river.size - 4 && v.lastDiscard[i])
            recent++;
        if (o.h[i] && v.exchanged.sent[i])
            same += d.risk;
        minwait += o.h[i] && d.risk < .01f;
    }
    float actual = o.t < 0 ? 0 : board.odds[o.t].risk;
    for (float k :
         {danger, score, forced * 10, weight, own, offers, pairs, face, recent / 5, same, minwait / 6.f,
          late, float(pass), float(hu), float(peng), actual, z[0] - actual, board.active / 3.f})
        add(k);
    for (int k : {4,   5,   7,   8,   16,  18,  25,  27,  29,  31,  36,  37,  38,  39,  41,
                  43,  70,  75,  76,  80,  96,  97,  98,  102, 103, 104, 114, 115, 116, 119,
                  120, 134, 138, 141, 142, 143, 144, 145, 146, 154, 155, 156, 165, 177})
        add(e.x[k]);
    for (float q : {actual, z[0], e.mean[3], e.mean[1], e.mean[2], e.mean[0] / 4, float(peng),
                    float(pass), float(hu), e.x[37]})
        for (float k : {danger, forced * 10, late, board.active / 3.f, e.x[37], e.x[38], e.x[96],
                        e.x[97], e.x[98], e.x[142], e.x[143], minwait / 6.f})
            add(q * k);
    return row;
}
} // namespace mingju::regional::adapt
