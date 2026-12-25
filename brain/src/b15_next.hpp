#pragma once
#include "b15_plans.hpp"
#include "b15_cs.hpp"
#include "b15.hpp"
namespace mingju::regional::plans {
// Project one draw plus the opportunities to claim a preceding discard.
// The continuation estimator is fitted only on afterstates where the
// immediate discard did not end the hand. Account for that event separately.
struct Forecast {
    float score = 0, win = 0, high = 0, deal = 0, expense = 0;
    float rate(float w, float b, float risk) const { return score + w * win + b * high - risk * deal; }
    Forecast offered(float hit, float cost) const {
        float survive = 1 - std::min(1.f, hit);
        return {survive * score - cost, survive * win, survive * high, survive * deal + hit,
                survive * expense + cost};
    }
    void advance(float p, const Forecast &to, const Forecast &from) {
        score += p * (to.score - from.score);
        win += p * (to.win - from.win);
        high += p * (to.high - from.high);
        deal += p * (to.deal - from.deal);
        expense += p * (to.expense - from.expense);
    }
};
struct Next {
    const View &v;
    Supply supply;
    float hit[27]{}, cost[27]{};
    float w, b, risk;
    Next(const View &view, const Balance &style)
        : v(view), supply(view), w(style[2] * .01f), b(style[3] * .01f), risk(style[4] * .01f) {
        for (int i = 0; i < 27; i++) {
            auto y = infer<6>(probabilityInput(v, i), supplyWeights);
            hit[i] = y[4];
            cost[i] = y[4] + 5 * y[5];
        }
    }
    template <size_t N>
    Forecast advance(const balance::Choice &o, const float (&weights)[N], float depth,
                     int refine) const {
        auto h = o.hand;
        auto packs = o.packs;
        auto evaluate = [&](const View &state, const Supply &pool) {
            auto x = pool.describe(state, h, packs);
            auto [win, large, self, bigSelf, deal, other, expensive, profit] = infer<8>(x, weights);
            float earned = win + 5 * large + 2 * self + 10 * bigSelf;
            float spent = deal + other + 5 * expensive;
            return Forecast{.75f * (earned - spent) + .25f * profit * 6, win, large, deal, spent};
        };
        auto base = evaluate(v, supply);
        if (!refine || v.left[0] <= 1)
            return base;
        View state = v;
        bool pass = o.action == "PASS";
        int turns = pass ? (v.seat - v.actor + 4) % 4 : 4;
        if (o.action.find("BU ") == 0)
            turns = 1;
        state.left[0] = std::max(0, v.left[0] - turns);
        auto next = evaluate(state, supply);
        auto value = next;
        for (int i = 0; i < 27; i++) {
            if (!supply.n[i])
                continue;
            float draw = supply.draw[i];
            float give = .7f * supply.fast[i] + .3f * supply.give[i];
            ++h[i];
            int pay = points(h, packs, -1);
            if (pay) {
                Forecast byDraw{float(pay * 3), 1, float(pay > 1)};
                Forecast byClaim{float(pay), 1, float(pay > 1)};
                value.advance(draw, byDraw, next);
                value.advance((turns - 1) * give, byClaim, next);
                --h[i];
                continue;
            }
            ++state.visible[i];
            auto pool = supply;
            float ratio = 1.f - 1.f / pool.n[i];
            pool.n[i]--;
            pool.draw[i] *= ratio;
            pool.give[i] *= ratio;
            pool.fast[i] *= ratio;
            pool.chi[i] *= ratio;
            auto best = [&](bool drawing) {
                // Select a small set for the expensive continuation estimate.
                float top = -1e6f, second = -1e6f;
                int first = -1, alt = -1;
                for (int t = 0; t < 27; t++)
                    if (h[t] && (!drawing || i != t)) {
                        --h[t];
                        auto z = handInput(state, h, packs);
                        auto q = changshaParent(z);
                        float u = (1.4f + w) * q[0] + (5 + b) * q[1] + 1.25f * (q[4] + 5 * q[5]) +
                                  .05f * z[37] + .1f * z[38] - cost[t] - risk * hit[t];
                        if (u > top) {
                            second = top;
                            alt = first;
                            top = u;
                            first = t;
                        } else if (u > second) {
                            alt = t;
                            second = u;
                        }
                        ++h[t];
                    }
                Forecast pick = drawing ? next.offered(hit[i], cost[i]) : next;
                for (int t : {first, refine > 1 ? alt : -1})
                    if (t >= 0) {
                        --h[t];
                        auto f = evaluate(state, pool).offered(hit[t], cost[t]);
                        if (f.rate(w, b, risk) > pick.rate(w, b, risk))
                            pick = f;
                        ++h[t];
                    }
                return pick;
            };
            auto drawn = best(true);
            value.advance(draw, drawn, next);
            --h[i];
            Forecast pong = next;
            if (turns > 1 && h[i] >= 2) {
                h[i] -= 2;
                packs.push_back({2, i, 1});
                pong = best(false);
                value.advance((turns - 1) * give, pong, next);
                h[i] += 2;
                packs.pop_back();
            }
            if (turns > 1) {
                Forecast chow = pong;
                for (int mid = std::max(i - 1, 9 * (i / 9) + 1);
                     mid <= std::min(i + 1, 9 * (i / 9) + 7); ++mid) {
                    int lo = mid - 1 + (i == mid - 1), hi = mid + 1 - (i == mid + 1);
                    if (!h[lo] || !h[hi])
                        continue;
                    --h[lo];
                    --h[hi];
                    packs.push_back({1, mid, 1});
                    auto f = best(false);
                    if (f.rate(w, b, risk) > chow.rate(w, b, risk))
                        chow = f;
                    ++h[lo];
                    ++h[hi];
                    packs.pop_back();
                }
                value.advance(supply.chi[i], chow, pong);
            }
            --state.visible[i];
        }
        // Discount gains when several projected opportunities compete.
        auto result = base;
        result.advance(depth, value, base);
        return result;
    }
};
} // namespace mingju::regional::plans
