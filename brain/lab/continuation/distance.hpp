#pragma once
#include "../../src/b15_transition.hpp"
#include "../../src/b15_targets.hpp"
namespace mingju::regional::reach {
using Lengths = array<int, 3>;
struct Path {
    Lengths distance{6, 6, 6};
    array<float, 3> mass{};
    int steps = 6, family = -1;
    float strength = 0;
    void add(const targets::Potential &p) {
        int i = 0;
        for (auto r : {&p.pungs, &p.pairs, &p.flush}) {
            for (int d = 1; d <= 3; d++)
                if (r->sum[d] > 0) {
                    if (d < distance[i] || (d == distance[i] && r->sum[d] > mass[i])) {
                        distance[i] = d;
                        mass[i] = r->sum[d];
                    }
                    if (d < steps || (d == steps && r->sum[d] > strength)) {
                        steps = d;
                        strength = r->sum[d];
                        family = i;
                    }
                    break;
                }
            i++;
        }
    }
};
inline bool eligible(const View &v) {
    if (v.lack[v.seat] >= 0 || v.legal.size() < 2 || v.fan.total > 0 || v.left[0] <= 0)
        return false;
    if (v.phase != "PLAY" && v.phase != "DRAW" && v.phase != "DISCARD")
        return false;
    for (auto &a : v.legal)
        if (a != "PASS" && !balance::width::call(a) && a.find("PLAY ") != 0)
            return false;
    return true;
}
inline vector<Path> paths(const View &v, const plans::Supply &pool, bool verify = false) {
    vector<Path> out(v.legal.size());
    unsigned live = 0;
    for (int t = 0; t < 27; t++)
        if (pool.n[t])
            live |= 1u << t;
    for (size_t i = 0; i < v.legal.size(); i++) {
        auto add = [&](const View &s, int discard) {
            auto h = s.hand;
            if (discard >= 0 && --h[discard] < 0)
                throw std::logic_error("not held");
            auto p = targets::estimate(h, s.packs, pool);
            if (verify) {
                for (int t = 0; t < 27; t++)
                    if (4 - s.visible[t] - s.hand[t] != pool.n[t])
                        throw std::logic_error("unseen pool changed");
                auto mask = waits::State(h, s.packs).masks();
                if (p.oneAway() != (mask.high & live))
                    throw std::logic_error("different winning tiles");
            }
            out[i].add(p);
        };
        auto &a = v.legal[i];
        if (balance::width::call(a)) {
            auto next = balance::width::postClaim(v, a);
            for (auto &op : next.legal)
                add(next, parse(op.substr(5)));
        } else
            add(v, a == "PASS" ? -1 : parse(a.substr(5)));
    }
    return out;
}
inline constexpr Balance normal{6, 1, 100, 280, 400, 40, 0, 100, 4, 10, 0, 0,
                                0, 0, 0,   0,   0,   0,  0, 0,   0, 0,  0, 794};
struct Decision {
    vector<Path> metric;
    int best = 6;
    size_t chosen = 0, other = 0;
    float risk = 0, prior = 0, extra = 0;
    Decision(const View &v, const string &current, bool verify = false) {
        actor::Observation obs(v);
        metric = paths(v, obs.pool, verify);
        chosen = std::find(v.legal.begin(), v.legal.end(), current) - v.legal.begin();
        if (chosen >= metric.size())
            throw std::logic_error("illegal original");
        for (auto &p : metric)
            best = std::min(best, p.steps);
        other = chosen;
        if (best >= metric[chosen].steps || best > 3)
            return;
        auto x = obs.choices();
        auto value = [&](size_t j) {
            auto y = transition::estimate(x[j], 794);
            return transition::score(y, normal, actor::forward(x[j], 785)[0], false);
        };
        float high = -1e30f;
        for (size_t j = 0; j < x.size(); j++)
            if (metric[j].steps == best) {
                float q = value(j) + .2f * std::log1p(metric[j].strength * 100);
                if (q > high) {
                    high = q;
                    other = j;
                }
            }
        risk = x[other][72] - x[chosen][72];
        prior = value(other) - value(chosen);
        extra = x[other][73] - x[chosen][73];
    }
    bool changed() const { return chosen != other; }
};
} // namespace mingju::regional::reach
