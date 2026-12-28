#include "policy.hpp"
#include "features.hpp"

namespace mingju::regional::gold {
namespace {
#include "csGold.inc"
#include "selected.inc"

// Flags in the first parameter choose the decision types to re-evaluate.
// The other parameters are in hundredths of an unmultiplied point.
enum Category { Discard, Claim, SmallWin, Kong, Sea };
Category category(const View &v) {
    if (v.phase == "SEA")
        return Sea;
    if (std::find(v.legal.begin(), v.legal.end(), "HU") != v.legal.end())
        return SmallWin;
    for (auto &op : v.legal)
        if (op.find("OPEN ") == 0 || op.find("BU ") == 0)
            return Kong;
    return v.phase == "PLAY" ? Claim : Discard;
}

struct Value {
    float net, win, high, loss, cost;
};
Value predict(const Input &x) {
    auto z = logits(x);
    float peak = std::max(0.f, *std::max_element(z.begin(), z.begin() + 6));
    float total = std::exp(-peak);
    for (int j = 0; j < 6; ++j) {
        z[j] = std::exp(z[j] - peak);
        total += z[j];
    }
    for (int j = 0; j < 6; ++j)
        z[j] /= total;
    auto [ron, bigRon, self, bigSelf, loss, paid, netError, costError] = z;
    // Keep the payout projection in sync with fit.py. The residual heads
    // learn the actual settlement including dealer and stacked-hand effects.
    float net =
        1.5f * ron + 6.75f * bigRon + 7.5f * self + 20 * bigSelf - 2.4f * loss - 3 * paid + 6 * netError;
    return {net, ron + bigRon + self + bigSelf, bigRon + bigSelf, loss, 2.4f * loss + 6 * costError};
}
} // namespace

array<float, 8> logits(const Input &x) { return balance::utility<256>(x, csGold); }

vector<string> moves(const View &v, const vector<Balance> &arms) {
    if (!v.gold || arms.empty() || !std::all_of(arms.begin(), arms.end(), trial))
        throw std::invalid_argument("CS2 requires cs-v2 and matching parameters");
    auto base = actor::historical(v, 5);
    vector<string> result(arms.size(), base);
    if (!eligible(v))
        return result;
    auto group = category(v);
    auto enabled = [&](const Balance &w) { return w[0] & (1 << group); };
    if (std::none_of(arms.begin(), arms.end(), enabled))
        return result;
    auto x = features(v);
    vector<float> best(arms.size(), -1.e30f);
    for (size_t i = 0; i < x.size(); ++i) {
        auto y = predict(x[i]);
        for (size_t k = 0; k < arms.size(); ++k) {
            auto &w = arms[k];
            if (!enabled(w))
                continue;
            float prior = group == Sea || group == Kong ? 0.f : x[i][232];
            float value = y.net + .01f * (w[1] * y.win + w[2] * y.high - w[3] * y.loss - w[4] * y.cost +
                                          w[5] * prior + w[6 + group] * (v.legal[i] == base));
            if (!std::isfinite(value))
                throw std::logic_error("nonfinite CS2 value");
            if (value > best[k] || (value == best[k] && v.legal[i] == base)) {
                best[k] = value;
                result[k] = v.legal[i];
            }
        }
    }
    return result;
}

Decision play(const View &v) {
    if (!v.gold)
        throw std::invalid_argument("CS2 requires cs-v2");
    if (v.legal.size() == 1)
        return {v.legal.front(), "only"};
    if (!eligible(v) || !(selected[0] & (1 << category(v))))
        return balanceAction(v, actor::routes);
    return {moves(v, {selected}).front(), "按长沙新版对局估计净分、和牌机会和放铳风险"};
}
} // namespace mingju::regional::gold
