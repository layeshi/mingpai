#pragma once
#include "../actor/returns.hpp"
#include "../../src/b15_transition.hpp"
namespace mingju::regional::replicas {
using Predictions = array<actor::Events, 3>;
struct Profile {
    actor::Features x{};
    Predictions p{};
    actor::Events mean{};
    float high = 0, risk = 0;
    Profile() = default;
    explicit Profile(const actor::Features &a) : x(a) {
        for (int k = 0; k < 3; k++) {
            p[k] = transition::estimate(x, array<int, 3>{794, 805, 810}[k]);
            for (int j = 0; j < 8; j++)
                mean[j] += p[k][j] / 3;
        }
        high = mean[1] + mean[3];
        risk = mean[4] + mean[5];
    }
    float score(bool defense) const {
        auto [r, b, s, t, l, d, u, w] = mean;
        float net = r + 6 * b + 3 * s + 18 * t - l - 6 * d - u - 6 * w;
        float win = r + b + s + t;
        return net + 1.5f * win + (defense ? 3.f : 6.f) * high + (defense ? 1.f : 3.f) * t -
               (defense ? 9.f : 4.f) * risk - .6f * (l + 6 * d);
    }
};
struct Option {
    string action;
    Profile old, alt;
    Option(const View &v, const string &base, bool defense) {
        if (v.lack[v.seat] >= 0 || v.legal.size() < 2 || v.left[0] < 8 ||
            (v.phase != "DRAW" && v.phase != "DISCARD" && v.phase != "PLAY"))
            return;
        for (auto &a : v.legal)
            if (actor::kind(a) > actor::Pung)
                return;
        auto x = actor::Observation(v).choices();
        old = Profile(x.at(actor::indexOf(v, base)));
        float best = -1.e30f;
        for (size_t j = 0; j < x.size(); j++) {
            if (v.legal[j] == base)
                continue;
            Profile q(x[j]);
            bool viable = defense
                              ? q.risk <= old.risk - .004f
                              : (q.high >= old.high + .005f || q.mean[3] >= old.mean[3] + .003f);
            if (viable && q.score(defense) > best) {
                best = q.score(defense);
                action = v.legal[j];
                alt = q;
            }
        }
    }
};
} // namespace mingju::regional::replicas
