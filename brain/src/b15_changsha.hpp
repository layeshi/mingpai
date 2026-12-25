#pragma once
#include "b15_cs.hpp"
#include "b15_cs_trade.hpp"
#include "b15_next.hpp"
#include "b15_threat.hpp"
#include "b15_dual.hpp"
#include "b15_history.hpp"
#include <numeric>
#include "b15_plans.hpp"
#include <optional>
namespace mingju::regional::balance {
#include "csDual.inc"
#include "csB13After.inc"
#include "csB14After.inc"
#include "csPlans.inc"
#include "csLinear.inc"
#include "csHistory.inc"
// 821..843 combine one of three learned styles with one of three fast estimators.
inline int combinedStyle(int code) {
    if (code >= 821 && code <= 843 && code % 10 >= 1 && code % 10 <= 3)
        return (code / 10) % 10 - 2;
    return -1;
}
inline int estimator(int code) {
    if (code == 701)
        return 501;
    if (combinedStyle(code) >= 0)
        return 500 + code % 10;
    return code >= 501 && code <= 605 ? code : 0;
}
inline Decision changshaRank(const View &v, const Balance &w, const vector<Choice> &options) {
    if (options.empty())
        return b14(v);
    float best = -1e10f;
    string pick;
    std::optional<plans::Supply> table;
    std::optional<plans::Next> next;
    if (w[23] % 100 == 13 || w[23] % 100 == 14)
        next.emplace(v, w);
    else if (w[23] != 701 && (w[19] || w[20] || w[21] || w[22]))
        table.emplace(v);
    for (auto &o : options) {
        auto pred = utility<256>(o.x, csDual);
        if (w[17] > 0 && w[17] <= 3) {
            for (int i = 0; i < 8; i++) {
                float z = std::inner_product(o.x.begin(), o.x.end(), csLinear[w[17] - 1][i], 0.f);
                pred[i] += w[18] * .01f * (z - pred[i]);
            }
        }
        auto [net, win, high, loss, cost, self, large, opponent] = pred;
        auto &x = o.x;
        float r = 0, big = 0;
        if (o.discard >= 0) {
            for (int s = 0; s < 4; s++)
                if (s != v.seat) {
                    auto z = w[23] >= 100 ? threat(v, s, o.discard)
                                          : infer<8>(observations(v, s, o.discard), csHistory);
                    r += z[0];
                    big += z[1];
                }
        }
        float u = net + (w[2] * win + w[3] * high - w[4] * loss - w[5] * cost + w[6] * self +
                         w[7] * large - w[8] * opponent) *
                            .01f;
        float previous = o.prior + .01f * (w[9] * x[160] + w[10] * x[161]);
        float val = previous + .01f * w[1] * (u - previous);
        val -= .01f * (w[11] * r + w[12] * big + w[13] * (r - x[223]) + w[14] * (big - x[224]));
        val += .01f * (w[15] * (o.action == "PENG") + w[16] * (o.action.find("CHI ") == 0));
        if (w[23] == 701) {
            // Score small and large waits and allow the cost of a dangerous
            // discard to depend on the value that is at stake.
            float chi = x[189], peng = x[190];
            val = previous +
                  .01f * (w[1] * (x[169] - x[164]) + w[2] * x[162] + w[3] * x[163] + w[4] * x[166] +
                          w[5] * x[171] + w[6] * x[176] + w[7] * (x[138] + 3 * x[139]) +
                          w[8] * (x[140] + 3 * x[141]) - w[11] * r - w[12] * big -
                          w[13] * (r - x[223]) - w[14] * (big - x[224]) + w[15] * peng + w[16] * chi +
                          w[17] * x[27] + w[18] * x[145] + w[19] * x[146] - w[20] * r * x[164] -
                          w[21] * r * x[0] + w[22] * (chi + peng) * x[0]);
        }
        int style = w[23] >= 201 && w[23] <= 203 ? w[23] - 201 : combinedStyle(w[23]);
        if (style >= 0) {
            auto tuned = styleScore(x, pred, style);
            val += (tuned - o.prior) * .01f * w[1] - .01f * w[1] * (u - previous);
        }
        if (next) {
            auto &weights = w[23] % 100 == 13 ? csB13After : csB14After;
            auto f = next->advance(o, weights, w[20] * .01f, w[21]).offered(r, r + 5 * big);
            float q = f.rate(next->w, next->b, next->risk) - w[22] * .01f * f.expense;
            val += w[19] * .01f * (q - val);
        }
        if (table) {
            auto input = table->describe(v, o.hand, o.packs);
            auto [won, bigWin, drawn, largeDraw, deal, other, paid, profit] = infer<8>(input, csPlans);
            float gain = won + 5 * bigWin + 2 * drawn + 10 * largeDraw;
            float penalty = r + 5 * big + r * gain;
            val += .01f * (w[19] * (gain - penalty - 6 * paid - val) + w[20] * won + w[21] * bigWin -
                           w[22] * deal);
        }
        if (val > best) {
            best = val;
            pick = o.action;
        }
    }
    return {pick, "比较进张、吃碰收益与不同对手的放铳风险"};
}
inline Decision changsha(const View &v, const Balance &w) {
    return changshaRank(v, w, shortlist(v, std::clamp(w[0], 1, 12), 0, estimator(w[23])));
}
} // namespace mingju::regional::balance
