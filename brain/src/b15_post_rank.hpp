#pragma once
#include "b15_post.hpp"
namespace mingju::regional::post {
#include "csPost.inc"
inline bool enabled(const Balance &w) { return w[23] >= 721 && w[23] <= 723; }
inline vector<string> rank(const View &v, const vector<Balance> &arms) {
    auto prior = [&]() { return vector<string>(arms.size(), balanceAction(v, commit::parent).action); };
    if (!eligible(v))
        return prior();
    auto list = targets::assess(v);
    if (list.empty())
        return prior();
    const auto &first = list.front();
    vector<string> result(arms.size(), first.action);
    auto ids = targets::choices(list);
    if (ids.empty())
        return result;
    bool pung = v.packs.back().type == 2;
    // A negative fan in DISCARD means no score was computed. The judge offers only PLAY.
    if (std::any_of(arms.begin(), arms.end(), [](auto &w) { return w[1] == 4; })) {
        auto normalized = v;
        normalized.fan.total = 0;
        auto baseline = balanceAction(normalized, commit::parent).action;
        for (size_t j = 0; j < arms.size(); j++)
            if (arms[j][1] == 4)
                result[j] = baseline;
    }
    Context state(v);
    auto start = state.describe(v, first);
    vector<float> best(arms.size(), 0);
    for (int i : ids) {
        auto &next = list[i];
        auto x = encode(v, first, next, start, state.describe(v, next));
        auto legacy = targets::difference(v, first, next);
        legacy[224] = 1;
        float gain = targets::estimateGain(legacy, horizon::parent, false);
        x[224] = 1;
        for (size_t j = 0; j < arms.size(); j++) {
            const auto &w = arms[j];
            if (!w[1] || w[1] == 4 || (w[1] == 2 && pung) || (w[1] == 3 && !pung) ||
                (w[11] && x[136] > .001f * w[11]))
                continue;
            auto &model = csPost[w[23] - 721 + 3 * pung];
            array<float, 8> y{};
            for (int k = 0; k < 8; k++)
                y[k] = std::inner_product(x.begin(), x.end(), model[k], 0.f);
            float delta =
                y[0] + .01f * (w[2] * y[1] + w[3] * y[2] - w[4] * y[3] - w[5] * y[4] + w[6] * y[5] +
                               w[7] * y[6] - w[8] * x[136] - w[9] * x[137] - w[10] + w[12] * gain);
            if (delta > best[j]) {
                best[j] = delta;
                result[j] = next.action;
            }
        }
    }
    return result;
}
} // namespace mingju::regional::post
