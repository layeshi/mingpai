#pragma once
#include "b15_paths_rank.hpp"
namespace mingju::regional::contrast {
inline constexpr Balance parent{6,  1, 168, 274, 458, 38, -3, 107, -6, 117, -4, 10,
                                12, 0, 0,   0,   0,   0,  0,  0,   0,  0,   0,  762};
using Profile = array<float, 112>;
using Row = targets::Row;
inline bool eligible(const View &v) {
    return v.lack[v.seat] < 0 && v.actor == v.seat && (v.phase == "DRAW" || v.phase == "DISCARD") &&
           v.left[0] > 0 && v.legal.size() > 1 &&
           std::all_of(v.legal.begin(), v.legal.end(),
                       [](const auto &a) { return a.find("PLAY ") == 0; });
}
struct Context {
    mates::State state;
    explicit Context(const View &v) : state(v) {}
    Profile profile(const View &v, const targets::Move &m) const {
        Profile x{};
        int j = 0;
        auto add = [&](float q) { x.at(j++) = q; };
        for (auto q : m.terms)
            add(q);
        int t = parse(m.action.substr(5));
        auto &pool = state.pool;
        auto z = horizon::evaluate(v, pool, t);
        for (float q : {z.ron, z.bigRon, z.draw, z.bigDraw, z.pay, z.other, z.cost, z.net, z.risk,
                        z.bigRisk, z.claim})
            add(q);
        auto adjust = trace::adjustment(v, t);
        for (auto q : adjust)
            add(q);
        array<float, 8> y{};
        if (pool.n[t] && v.hand[t] <= 2)
            y = infer<8>(state.encode(v, t), mates::csMates);
        for (float q : y)
            add(q);
        auto g = pungs::possible(v) ? infer<8>(pungs::encode(v, t, state), pungs::csPungs)
                                    : array<float, 8>{};
        for (float q : g)
            add(q);
        auto h = v.hand;
        --h[t];
        auto light = infer<8>(pool.describe(v, h, v.packs), balance::csB14After);
        for (float q : light)
            add(q);
        for (int i = -2; i <= 2; i++) {
            int k = t + i;
            if (k < 0 || k / 9 != t / 9)
                for (int n = 0; n < 5; n++)
                    add(-1);
            else {
                add(h[k] / 3.f);
                add(pool.n[k] / 4.f);
                add(pool.draw[k]);
                add(pool.give[k]);
                add(pool.risk[k]);
            }
        }
        for (float q : {float(t % 3 == 1), float(t % 9 == 0 || t % 9 == 8), float(v.lastDiscard[t] > 0),
                        float(v.hand[t] >= 2), float(v.hand[t] >= 3), float(v.discarded[v.seat][t]),
                        float(v.visible[t]), float(v.exposed[v.seat][t])})
            add(q);
        for (auto mask :
             {waits::State(h, v.packs).masks().win, waits::State(h, v.packs).masks().high}) {
            float copies = 0, draw = 0, give = 0, fast = 0;
            for (; mask; mask &= mask - 1) {
                int k = __builtin_ctz(mask);
                copies += pool.n[k];
                draw += pool.draw[k];
                give += pool.give[k];
                fast += pool.fast[k];
            }
            add(copies / 8.f);
            add(draw);
            add(give);
            add(fast);
        }
        if (j != 112)
            throw std::logic_error("profile width");
        return x;
    }
    Row encode(const View &v, const Profile &a, const Profile &b) const {
        Row x{};
        for (int k = 0; k < 112; k++) {
            x[k] = b[k] - a[k];
            x[112 + k] = (a[k] + b[k]) * .5f;
        }
        int j = 224;
        auto add = [&](float q) { x.at(j++) = q; };
        for (float q : state.future)
            add(q);
        int suit[3]{}, pairs = 0, trip = 0, eye = 0;
        for (auto &p : v.packs)
            suit[p.tile / 9] += 3;
        for (int t = 0; t < 27; t++) {
            suit[t / 9] += v.hand[t];
            pairs += v.hand[t] == 2;
            trip += v.hand[t] >= 3;
            eye += v.hand[t] >= 2 && t % 3 == 1;
        }
        for (float q : {float(pungs::possible(v)), v.left[0] / 54.f, float(v.phase == "DISCARD"),
                        float(v.seat == 0), float(v.packs.size()), float(pairs), float(trip),
                        float(eye), float(*std::max_element(suit, suit + 3))})
            add(q);
        for (int s = 1; s <= 3; s++) {
            int k = (s + v.seat) % 4;
            add(std::accumulate(v.exposed[k].begin(), v.exposed[k].end(), 0) / 12.f);
            add(std::accumulate(v.discarded[k].begin(), v.discarded[k].end(), 0) / 15.f);
        }
        for (int k : {0, 2, 7, 12, 17, 18, 21, 22, 39})
            add(std::abs(x[k]));
        if (j != 256)
            throw std::logic_error("comparison width");
        return x;
    }
};
struct Set {
    int original = -1;
    vector<targets::Move> list;
    vector<int> ids;
    Set(const View &v, const string &base) : list(targets::assess(v)) {
        if (list.size() < 2)
            return;
        for (int i = 0; i < int(list.size()); i++)
            if (list[i].action == base)
                original = i;
        if (original < 0)
            return;
        for (int i = 0; i < int(list.size()); i++)
            if (i != original && (list[i].known || list[i].terms[0] >= list[original].terms[0] - .32f))
                ids.push_back(i);
    }
};
} // namespace mingju::regional::contrast
