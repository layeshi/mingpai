#pragma once
#include "b15_mates.hpp"
namespace mingju::regional::pungs {
inline bool possible(const View &v) {
    return std::none_of(v.packs.begin(), v.packs.end(), [](const Pack &p) { return p.type == 1; });
}
using Input = array<float, 192>;
// Describe the thirteen-tile state directly after a discard, or when passing a call.
inline Input encode(const View &v, int discard, const mates::State &state) {
    Input x{};
    int j = 0;
    auto add = [&](float a) { x.at(j++) = a; };
    auto h = v.hand;
    if (discard >= 0)
        --h.at(discard);
    int pairs = 0, trip = v.packs.size(), singles = 0;
    int suit[3]{};
    for (auto &p : v.packs)
        suit[p.tile / 9] += 3;
    vector<array<float, 10>> tiles;
    for (int t = 0; t < 27; t++)
        if (h[t]) {
            int n = state.pool.n[t];
            singles += h[t] == 1;
            pairs += h[t] == 2;
            trip += h[t] >= 3;
            suit[t / 9] += h[t];
            array<float, 8> y{};
            if (n && h[t] <= 2) {
                auto q = v;
                q.hand = h;
                if (discard >= 0)
                    q.visible[discard]++;
                y = infer<8>(state.encode(q, t), mates::csMates);
            }
            tiles.push_back({float(std::min(h[t], 3)), y[1], y[0], y[6], y[7], float(n) / 3,
                             state.pool.draw[t], state.pool.give[t], state.pool.risk[t],
                             float(t % 3 == 1)});
        }
    std::sort(tiles.begin(), tiles.end(), std::greater<array<float, 10>>());
    for (auto &tile : tiles)
        for (float q : tile)
            add(q);
    if (j > 130)
        throw std::logic_error("invalid standing count");
    j = 130;
    for (float q : state.future)
        add(q);
    auto goals = targets::estimate(h, v.packs, state.pool);
    for (auto *r : {&goals.pungs, &goals.pairs, &goals.flush}) {
        for (int i = 1; i <= 5; i++)
            add(std::log1p(r->sum[i]));
        add(r->value(.6f));
        add(r->value(1.f));
    }
    auto shape = waits::State(h, v.packs).masks();
    for (unsigned m : {shape.win, shape.high, goals.pungs.near}) {
        float n = 0, draw = 0, give = 0;
        for (; m; m &= m - 1) {
            int t = __builtin_ctz(m);
            n += state.pool.n[t];
            draw += state.pool.draw[t];
            give += state.pool.give[t];
        }
        add(n / 8);
        add(draw);
        add(give);
    }
    for (float q : {float(pairs), float(trip), float(singles), float(v.packs.size()), float(v.left[0]),
                    float(discard < 0), float(v.phase == "DISCARD"),
                    float(*std::max_element(suit, suit + 3)), float(v.seat == 0),
                    float(pairs + trip >= 5), float(pairs + trip >= 4), float(pairs + trip >= 3)})
        add(q);
    auto risk = discard >= 0 ? balance::jointPrediction(v, "PLAY " + code(discard)) : array<float, 8>{};
    for (float q : risk)
        add(q);
    for (int s = 0; s < 4; s++)
        add(std::accumulate(v.exposed[(s + v.seat) % 4].begin(), v.exposed[(s + v.seat) % 4].end(), 0) /
            12.f);
    if (j != 192)
        throw std::logic_error("pung input width");
    return x;
}
} // namespace mingju::regional::pungs
