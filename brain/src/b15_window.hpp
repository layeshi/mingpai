#pragma once
#include "../lab/tiles/tokens.hpp"
#include "b15_transition.hpp"

namespace mingju::regional::pungwindow {
#include "csPungWindow.inc"
inline bool enabled(const Balance &w) { return w[23] == 806; }
using Forecast = array<array<float, 6>, 27>;
inline Forecast predict(const tiles::Board &board, float left, float packs, float discard) {
    static_assert(std::size(csPungWindow) == 33 * 12 + 89 * 32 + 33 * 6);
    array<array<float, 12>, 27> h{};
    array<float, 36> pools{};
    int count = 0, pairs = 0, triples = 0, suits[3]{}, groups[3]{};
    Forecast result{};
    for (int t = 0; t < 27; t++) {
        auto &x = board[t];
        if (x[0])
            continue;
        auto p = csPungWindow;
        h[t] = dense<12>(x, p, true);
        int n = x[1] + 2 * x[2] + 3 * x[3] + 4 * x[4];
        count++;
        pairs += n == 2;
        triples += n >= 3;
        suits[t / 9] += n;
        groups[t / 9] += n >= 2;
        int offset = n == 1 ? 0 : n == 2 ? 12 : 24;
        float divisor = n == 1 ? 6 : n == 2 ? 4 : 3;
        for (int j = 0; j < 12; j++)
            pools[offset + j] += h[t][j] / divisor;
    }
    for (int t = 0; t < 27; t++) {
        if (board[t][0])
            continue;
        array<float, 88> x{};
        std::copy(board[t].begin(), board[t].end(), x.begin());
        std::copy(h[t].begin(), h[t].end(), x.begin() + 32);
        std::copy(pools.begin(), pools.end(), x.begin() + 44);
        int j = 80;
        for (float f : {left / 54, packs / 4, discard, count / 14.f, pairs / 6.f, triples / 4.f,
                        suits[t / 9] / 14.f, groups[t / 9] / 5.f})
            x.at(j++) = f;
        auto p = csPungWindow + 33 * 12;
        auto a = dense<32>(x, p, true);
        result[t] = dense<6>(a, p, false);
        for (auto &f : result[t])
            f = 1.f / (1.f + std::exp(-std::clamp(f, -40.f, 40.f)));
    }
    return result;
}
inline vector<string> moves(const View &v, const vector<Balance> &arms) {
    auto original = actor::historical(v, 5);
    vector<string> out(arms.size(), original);
    if (v.legal.size() == 1)
        return out;
    bool consider = v.actor == v.seat && v.left[0] > 0 &&
        std::none_of(v.packs.begin(), v.packs.end(), [](auto &m) { return m.type == 1; }) &&
        std::all_of(v.legal.begin(), v.legal.end(), [](auto &a) { return a.find("PLAY ") == 0; });
    if (!consider && std::none_of(arms.begin(), arms.end(), [](auto &w) { return w[1] == 1; }))
        return out;
    actor::Observation obs(v);
    auto rows = obs.choices();
    Forecast prediction{};
    int base = std::find(v.legal.begin(), v.legal.end(), original) - v.legal.begin();
    if (consider)
        prediction = predict(tiles::encode(v, obs.pool), v.left[0], v.packs.size(), v.phase == "DISCARD");
    int before = consider ? tiles::tileOf(v, original) : 0;
    vector<float> best(arms.size(), -1.e30f);
    for (size_t i = 0; i < rows.size(); i++) {
        int t = consider ? tiles::tileOf(v, v.legal[i]) : 0;
        auto y = transition::estimate(rows[i], 794);
        auto prior = actor::forward(rows[i], 785)[0];
        for (size_t j = 0; j < arms.size(); j++) {
            auto &w = arms[j];
            if (!w[1] || (w[1] != 1 && !consider))
                continue;
            float q = transition::score(y, w, prior, v.legal[i] == original);
            if (consider && t != before) {
                auto &a = prediction[t];
                auto &b = prediction[before];
                float gain = .01f * (w[10] * (b[2] - a[2]) + w[11] * (a[1] - b[1]) +
                                     w[12] * (a[4] - b[4]));
                if (w[1] >= 2 && (gain <= .001f * w[14] ||
                    (w[1] == 3 && (v.hand[t] != 1 || v.hand[before] != 1))))
                    continue;
                if (w[13] && rows[i][72] - rows.at(base)[72] > .001f * w[13])
                    continue;
                q += gain;
            }
            if (!std::isfinite(q))
                throw std::logic_error("nonfinite opportunity");
            if (q > best[j]) {
                best[j] = q;
                out[j] = v.legal[i];
            }
        }
    }
    return out;
}
} // namespace mingju::regional::pungwindow
