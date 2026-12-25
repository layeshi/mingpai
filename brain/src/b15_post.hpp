#pragma once
#include "b15_commit.hpp"
namespace mingju::regional::post {
inline bool eligible(const View &v) {
    return v.lack[v.seat] < 0 && v.actor == v.seat && v.phase == "DISCARD" && !v.packs.empty() &&
           v.legal.size() > 1 && v.left[0] > 0 &&
           std::all_of(v.legal.begin(), v.legal.end(), [](auto &op) { return op.find("PLAY ") == 0; });
}
struct Context {
    mates::State state;
    explicit Context(const View &v) : state(v) {}
    array<float, 32> describe(const View &v, const targets::Move &m) const {
        int t = parse(m.action.substr(5));
        auto q = horizon::evaluate(v, state.pool, t);
        array<float, 8> y{};
        if (v.hand[t] <= 2 && state.pool.n[t])
            y = infer<8>(state.encode(v, t), mates::csMates);
        array<float, 32> f{};
        int j = 0;
        auto add = [&](float z) { f.at(j++) = z; };
        for (float z : {q.ron, q.bigRon, q.draw, q.bigDraw, q.pay, q.other, q.cost, q.net, q.risk,
                        q.bigRisk, q.claim})
            add(z);
        for (float z : y)
            add(z);
        for (float z : {float(t % 3 == 1), float(t / 9 == v.packs.back().tile / 9),
                        float(v.hand[t] >= 2), float(v.hand[t] >= 3), float(state.pool.n[t]) / 3,
                        state.pool.draw[t], state.pool.give[t], state.pool.fast[t], state.pool.risk[t],
                        float(v.visible[t]) / 4, float(v.discarded[v.seat][t] > 0),
                        float(t % 9 == 0 || t % 9 == 8), float(v.hand[t] == 1 && state.pool.n[t] == 0)})
            add(z);
        if (j != 32)
            throw std::logic_error("post features");
        return f;
    }
};
inline targets::Row encode(const View &v, const targets::Move &a, const targets::Move &b,
                           const array<float, 32> &u, const array<float, 32> &z) {
    auto x = targets::difference(v, a, b);
    for (int i = 0; i < 32; i++) {
        float d = z[i] - u[i];
        x[128 + i] = d;
        x[160 + i] = d * std::clamp(std::max(u[8], z[8]) * 12, 0.f, 1.f);
        x[192 + i] = d * v.left[0] / 54.f;
        x[224 + i] = d * v.packs.size() / 4.f;
    }
    x[224] = v.packs.back().type == 2;
    return x;
}
} // namespace mingju::regional::post
