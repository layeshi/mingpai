#pragma once
#include "b15_gift.hpp"
namespace mingju::regional::gift {
#include "giftDual.inc"
#include "scOpeningChoice.inc"
inline Decision compareSwaps(const View &v, int code) {
    int idx = (code - 4000) / 200;
    float share = (code - 4000) % 200 * .01f;
    string pick;
    float best = -1.e9f;
    for (auto &op : v.legal) {
        Input x{};
        float prior = score(v, op, &x);
        float value = prior + share * std::inner_product(x.begin(), x.end(), scOpeningChoice[idx], 0.f);
        if (value > best) {
            best = value;
            pick = op;
        }
    }
    return {pick, "比较保留的牌型和送给下家的牌可能带来的得失"};
}
inline Decision select(const View &v, const Balance &w) {
    float best = -1e9f;
    string choice;
    int mode = w[0] / 1000;
    float portion = (w[0] % 1000) * .01f;
    for (auto &op : v.legal) {
        Input row{};
        float prior = score(v, op, &row);
        auto z = balance::utility<256>(row, giftDual);
        auto [net, win, high, loss, cost, other, large, swing] = z;
        float adjusted = net + .7f * win + 1.6f * high - 3.5f * loss;
        if (mode == 7)
            adjusted -= .4f * other + .6f * large + .40f * swing;
        if (mode == 8)
            adjusted += .5f * high - 1.5f * loss - .25f * cost;
        if (mode == 9)
            adjusted +=
                .75f * high - 1.5f * loss - .25f * cost - .3f * other - .4f * large - .28f * swing;
        float total = prior + portion * (adjusted - prior);
        if (total > best) {
            best = total;
            choice = op;
        }
    }
    return {choice, "按保留的牌型和换出三张可能给下家带来的收益选牌"};
}
} // namespace mingju::regional::gift
