#pragma once
#include "b15_accept.hpp"

namespace mingju::regional::livewait {
using Row = array<float, 256>;
struct Candidate {
    int t;
    waits::Mask mask;
    Row x{};
};
inline vector<Candidate> options(const View &v) {
    vector<Candidate> result;
    if (v.actor != v.seat || (v.phase != "DRAW" && v.phase != "DISCARD") || v.left[0] <= 0 ||
        v.fan.total || v.legal.size() < 2)
        return result;
    waits::State state(v.hand, v.packs);
    unsigned available = 0;
    for (int t = 0; t < 27; t++)
        if (v.hand[t] + v.visible[t] < 4)
            available |= 1u << t;
    for (auto &a : v.legal)
        if (a.find("PLAY ") == 0) {
            int t = parse(a.substr(5));
            state.change(t, -1);
            auto m = state.masks();
            state.change(t, 1);
            m.win &= available;
            m.high &= available;
            if (m.win)
                result.push_back({t, m});
        }
    return result;
}
inline bool prepare(const View &v, const string &base, vector<Candidate> &list) {
    if (list.size() < 2 || base.find("PLAY ") != 0)
        return false;
    int t = parse(base.substr(5));
    auto it = std::find_if(list.begin(), list.end(), [&](auto &a) { return a.t == t; });
    if (it == list.end())
        return false;
    std::iter_swap(list.begin(), it);
    plans::Supply pool(v);
    for (auto &a : list) {
        auto h = v.hand;
        --h[a.t];
        auto f = pool.describe(v, h, v.packs);
        std::copy(f.begin(), f.end(), a.x.begin());
        auto pred = infer<8>(f, balance::csB14After);
        std::copy(pred.begin(), pred.end(), a.x.begin() + 216);
        int j = 224;
        auto add = [&](float x) { a.x.at(j++) = x; };
        add(a.mask.high != 0);
        auto joint = balance::jointPrediction(v, "PLAY " + code(a.t));
        add(joint[0]);
        add(joint[1]);
        add(joint[6]);
        add(pool.risk[a.t]);
        float danger = 0, big = 0, claim = 0;
        for (int s = 0; s < 4; s++)
            if (s != v.seat) {
                auto q = balance::threat(v, s, a.t);
                danger += q[0];
                big += q[1];
                claim += q[3];
            }
        add(danger);
        add(big);
        add(claim);
        for (auto mask : {a.mask.win, a.mask.high}) {
            float copies = 0, draw = 0, give = 0, fast = 0, late = 0, force = 0, alone = 0, weak = 0,
                  terminal = 0;
            for (; mask; mask &= mask - 1) {
                int k = __builtin_ctz(mask);
                copies += pool.n[k];
                draw += pool.draw[k];
                give += pool.give[k];
                fast += pool.fast[k];
                late += v.lastDiscard[k] > 0 && v.lastDiscard[k] + 6 > v.river.size;
                force += pool.n[k] * (k % 3 == 1);
                alone += pool.n[k] == 1;
                weak += v.visible[k] >= 2;
                terminal += pool.n[k] * (k % 9 == 0 || k % 9 == 8);
            }
            for (float z : {copies / 8, draw, give, fast, late, force / 4, alone, weak, terminal / 4})
                add(z);
            float chance = draw + 1.5f * (give + fast);
            float horizon = std::min(5.f, .25f * v.left[0]);
            float time = (1 - std::exp(-chance * horizon)) / std::max(.00001f, chance);
            add(time * chance);
            add(time * (chance + 2 * draw));
            add((1 - joint[0]) * time * (chance + 2 * draw));
        }
        if (j != 256)
            throw std::logic_error("live wait width");
    }
    return true;
}
inline Row difference(const Candidate &origin, const Candidate &next) {
    Row x{};
    for (int i = 0; i < 256; i++)
        x[i] = next.x[i] - origin.x[i];
    x[224] = (origin.mask.high || next.mask.high) ? 1 : 0;
    return x;
}
} // namespace mingju::regional::livewait
