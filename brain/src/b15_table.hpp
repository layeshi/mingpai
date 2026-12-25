#pragma once
#include "../lab/table_model/observation.hpp"
#include "b15_transition.hpp"
namespace mingju::regional::tablemodel {
#include "csTable.inc"
using Estimates = array<array<array<float, 8>, 27>, 3>;
inline Estimates inferTable(const Observation &x) {
    static_assert(std::size(csTable) == 49 * 24 + 81 * 24 + 25 * 8);
    array<array<array<float, 24>, 27>, 3> h{};
    Estimates y{};
    for (int s = 0; s < 3; s++)
        for (int t = 0; t < 27; t++) {
            auto p = csTable;
            h[s][t] = dense<24>(x[s][t], p, true);
        }
    for (int s = 0; s < 3; s++)
        for (int t = 0; t < 27; t++) {
            array<float, 80> a{};
            std::copy(h[s][t].begin(), h[s][t].end(), a.begin());
            int j = 24;
            for (int offset : {-2, -1, 1, 2}) {
                int k = t + offset;
                if (k >= 0 && k / 9 == t / 9)
                    std::copy_n(h[s][k].begin(), 8, a.begin() + j);
                j += 8;
            }
            for (int c = 0; c < 8; c++) {
                for (int k = 0; k < 27; k++) {
                    if (k / 9 == t / 9)
                        a[56 + c] += h[s][k][c] / 9;
                    a[64 + c] += h[s][k][c] / 27;
                }
                for (int r = 0; r < 3; r++)
                    a[72 + c] += h[r][t][c] / 3;
            }
            auto p = csTable + 49 * 24;
            auto g = dense<24>(a, p, true);
            auto &z = y[s][t];
            z = dense<8>(g, p, false);
            auto &o = x[s][t];
            z[0] += std::log(std::max(.015f, o[44]) / std::max(.015f, o[45] * o[46]));
            for (int k = 1; k <= 4; k++) {
                float q = std::clamp(o[39 + k], 1.e-6f, 1.f - 1.e-6f);
                z[k] += std::log(q / (1 - q));
            }
            z[5] += std::log(24 * std::max(.0003f, o[39]));
            z[6] -= 2.5f;
            z[7] += 1;
            for (int k : {1, 2, 3, 4, 6, 7})
                z[k] = 1.f / (1.f + std::exp(-std::clamp(z[k], -35.f, 35.f)));
        }
    // Include a fixed zero logit for the stock, or for no discard after a win or replacement.
    auto normalize = [](int count, auto get) {
        float high = 0;
        for (int i = 0; i < count; i++)
            high = std::max(high, get(i));
        float sum = std::exp(-high);
        for (int i = 0; i < count; i++) {
            auto &a = get(i);
            a = std::exp(a - high);
            sum += a;
        }
        for (int i = 0; i < count; i++)
            get(i) /= sum;
    };
    for (int t = 0; t < 27; t++)
        normalize(3, [&](int s) -> float & { return y[s][t][0]; });
    for (int s = 0; s < 3; s++)
        normalize(27, [&](int t) -> float & { return y[s][t][5]; });
    return y;
}
struct Update {
    array<float, 27> hit{}, high{}, draw{}, give{}, chow{};
    explicit Update(const View &v) {
        auto x = encode(v);
        auto y = inferTable(x);
        for (int t = 0; t < 27; t++) {
            float remaining = 1.f, safe = 1.f;
            for (int s = 0; s < 3; s++) {
                auto &z = y[s][t];
                remaining -= z[0];
                high[t] += safe * std::min(z[1], z[2]);
                safe *= 1 - z[1];
                if (x[s][t][46])
                    give[t] += z[5];
            }
            hit[t] = 1 - safe;
            draw[t] = x[0][t][46] * std::max(0.f, remaining);
            if (x[0][t][46])
                chow[t] = y[2][t][5];
        }
        for (auto ptr : {&draw, &give, &chow}) {
            float z = std::accumulate(ptr->begin(), ptr->end(), 0.f);
            if (!(z > 0))
                throw std::logic_error("empty opportunity");
            for (auto &q : *ptr)
                q /= z;
        }
    }
    void apply(actor::Observation &a, int risk, int stock, int release) const {
        auto blend = [](float &z, float dest, int pct) { z += .01f * pct * (dest - z); };
        auto &pool = a.pool;
        for (int t = 0; t < 27; t++) {
            if (stock)
                blend(pool.draw[t], draw[t], stock);
            if (release) {
                blend(pool.give[t], give[t], release / 2);
                blend(pool.fast[t], give[t], release);
                blend(pool.chi[t], chow[t], release);
            }
            if (!risk)
                continue;
            blend(pool.risk[t], hit[t] + 5 * high[t], risk);
            if (a.v.hand[t]) {
                auto &d = a.danger[t];
                d = balance::jointPrediction(a.v, "PLAY " + code(t));
                blend(d[0], hit[t], risk);
                blend(d[1], high[t], risk);
                blend(d[6], (hit[t] + 5 * high[t]) / 6, risk);
                a.computed[t] = true;
            }
        }
    }
};
inline bool enabled(const Balance &w) { return w[23] == 801; }
inline vector<string> moves(const View &v, const vector<Balance> &arms) {
    auto parent = actor::historical(v, 5);
    vector<string> result(arms.size(), parent);
    if (v.legal.size() == 1)
        return result;
    bool use = v.actor == v.seat && (v.phase == "DRAW" || v.phase == "DISCARD") && v.left[0] > 0 &&
               v.fan.total <= 0;
    std::optional<Update> update;
    if (use)
        update.emplace(v);
    actor::Observation basic(v);
    using Key = array<int, 3>;
    vector<Key> keys;
    vector<vector<actor::Features>> rows;
    for (size_t j = 0; j < arms.size(); j++) {
        auto &w = arms[j];
        if (!w[1])
            continue;
        Key key = use ? Key{w[10], w[11], w[12]} : Key{};
        size_t k = std::find(keys.begin(), keys.end(), key) - keys.begin();
        if (k == keys.size()) {
            auto a = basic;
            if (use)
                update->apply(a, key[0], key[1], key[2]);
            keys.push_back(key);
            rows.push_back(a.choices());
        }
        float best = -1.e30f;
        for (size_t i = 0; i < rows[k].size(); i++) {
            auto &x = rows[k][i];
            auto y = transition::estimate(x, 794);
            float q = transition::score(y, w, actor::forward(x, 785)[0], v.legal[i] == parent);
            if (!std::isfinite(q))
                throw std::logic_error("bad value");
            if (q > best) {
                best = q;
                result[j] = v.legal[i];
            }
        }
    }
    return result;
}
} // namespace mingju::regional::tablemodel
