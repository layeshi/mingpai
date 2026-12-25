#pragma once
#include "b15_horizon_rank.hpp"
namespace mingju::regional::claimvalue {
using Row = array<float, 256>;
inline bool eligible(const View &v) {
    return v.phase == "PLAY" && v.actor != v.seat && v.lack[v.seat] < 0 && !v.fan.total &&
           v.legal.size() > 1 && std::all_of(v.legal.begin(), v.legal.end(), [](auto &s) {
               return s == "PASS" || balance::width::call(s);
           });
}
inline string alternative(const View &v, const string &op) {
    if (balance::width::call(op))
        return op;
    for (auto &m : targets::assess(v))
        if (balance::width::call(m.action))
            return m.action;
    for (auto &s : v.legal)
        if (balance::width::call(s))
            return s;
    throw std::logic_error("no legal response");
}
struct Plan {
    string take;
    int discard;
    Row x{};
};
inline Plan evaluate(const View &v, const string &base) {
    Plan a{alternative(v, base), -1};
    auto w = balance::width::postClaim(v, a.take);
    auto answer = balanceAction(w, horizon::parent).action;
    if (answer.find("PLAY ") != 0)
        throw std::logic_error("missing discard");
    a.discard = parse(answer.substr(5));
    plans::Supply before(v), after(w);
    auto h = w.hand;
    --h[a.discard];
    auto start = horizon::encode(v, v.hand, v.packs, before);
    auto end = horizon::encode(w, h, w.packs, after);
    auto hazard = balance::jointPrediction(w, answer);
    int j = 0;
    auto add = [&](float q) { a.x.at(j++) = q; };
    auto profile = [&](const Row &state) {
        auto y = balance::utility<256>(state, horizon::csHorizon);
        for (int k = 0; k < 6; k++)
            y[k] = 1.f / (1.f + std::exp(-y[k]));
        plans::Features features{};
        std::copy_n(state.begin(), 216, features.begin());
        auto ref = infer<8>(features, balance::csB14After);
        for (auto q : y)
            add(q);
        for (auto q : ref)
            add(q);
        for (int k : {0,   11,  14,  15,  17,  19,  21,  24,  27,  29,  31,  35,  36,  37,
                      38,  39,  40,  41,  42,  43,  45,  46,  70,  91,  108, 109, 112, 114,
                      115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126})
            add(state[k]);
        for (int k = 216; k < 256; k++)
            add(state[k]);
    };
    profile(start);
    profile(end);
    for (float q : hazard)
        add(q);
    int gap = (v.seat + 4 - v.actor) % 4;
    int turns = v.left[0] < gap ? 0 : 1 + (v.left[0] - gap) / 4;
    for (float q : {float(base == "PASS"),
                    v.left[0] / 54.f,
                    gap / 3.f,
                    turns / 14.f,
                    float(turns == 0),
                    float(turns == 1),
                    float(v.packs.size()) / 4,
                    float(v.tile % 3 == 1),
                    before.draw[v.tile],
                    before.give[v.tile],
                    before.fast[v.tile],
                    before.risk[v.tile],
                    float(v.hand[v.tile]) / 4,
                    float(v.visible[v.tile]) / 4,
                    float(a.discard % 3 == 1),
                    float(a.discard / 9 == v.tile / 9),
                    float(a.discard == v.tile),
                    after.draw[a.discard],
                    after.give[a.discard],
                    after.fast[a.discard],
                    after.risk[a.discard],
                    float(h[a.discard]) / 3,
                    float(h[a.discard] > 0),
                    float(a.take == "PENG")})
        add(q);
    if (j != 224)
        throw std::logic_error("claim features");
    add(a.take == "PENG");
    float late = 1.f - v.left[0] / 54.f;
    for (float factor : {late, float(base == "PASS"), std::clamp(7 * hazard[0], 0.f, 1.f)}) {
        for (int k : {0, 1, 2, 3, 4, 6, 7, 8, 9, 11})
            add(factor * (a.x[96 + k] - a.x[k]));
    }
    add(hazard[0] * (a.x[97] + a.x[99]));
    if (j != 256)
        throw std::logic_error("claim interactions");
    return a;
}
} // namespace mingju::regional::claimvalue
