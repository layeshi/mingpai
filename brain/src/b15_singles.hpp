#pragma once
#include "../lab/singles/options.hpp"
namespace mingju::regional::singles {
#include "csSingles.inc"
inline bool enabled(const Balance &w) { return w[23] == 803; }
inline array<float, 10> inferSet(const Input &x) {
    static_assert(std::size(csSingles) == 257 * 80 + 81 * 40 + 41 * 10);
    auto p = csSingles;
    auto h = dense<80>(x, p, true);
    auto g = dense<40>(h, p, true);
    auto z = dense<10>(g, p, false);
    float top = std::max(0.f, *std::max_element(z.begin(), z.begin() + 8));
    float total = std::exp(-top);
    for (int i = 0; i < 8; i++) {
        z[i] = std::exp(z[i] - top);
        total += z[i];
    }
    for (int i = 0; i < 8; i++)
        z[i] /= total;
    for (int i = 8; i < 10; i++)
        z[i] = 1.f / (1.f + std::exp(-std::clamp(z[i], -35.f, 35.f)));
    return z;
}
inline vector<string> moves(const View &v, const vector<Balance> &arms) {
    auto parent = actor::historical(v, 5);
    vector<string> out(arms.size(), parent);
    if (v.legal.size() == 1)
        return out;
    Options o(v, parent);
    if (o.ids.size() < 2)
        return out;
    auto rows = choices(v, o);
    vector<float> best(arms.size(), -1.e30f);
    for (size_t i = 0; i < rows.size(); i++) {
        auto &move = v.legal.at(o.ids[i]);
        auto z = inferSet(rows[i]);
        transition::Events events{};
        std::copy_n(z.begin(), 8, events.begin());
        for (size_t j = 0; j < arms.size(); j++) {
            auto &w = arms[j];
            if (!w[1] || o.groups < w[1])
                continue;
            auto q = transition::score(events, w, rows[i][255], move == parent);
            q += .01f * (w[11] * z[9] - w[10] * z[8]);
            if (!std::isfinite(q))
                throw std::logic_error("invalid singleton score");
            if (q > best[j]) {
                best[j] = q;
                out[j] = move;
            }
        }
    }
    return out;
}
} // namespace mingju::regional::singles
