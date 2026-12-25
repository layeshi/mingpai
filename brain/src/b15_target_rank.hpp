#pragma once
#include "b15_targets.hpp"
#include "b15_diverse.hpp"
#include "b15_accept_rank.hpp"
#include "b15_claim.hpp"
namespace mingju::regional::targets {
inline bool enabled(const Balance &w) { return w[23] == 591; }
inline Potential project(const View &v, const balance::diverse::Plan &o, const plans::Supply &pool) {
    auto h = v.hand;
    auto p = v.packs;
    if (balance::width::call(o.action)) {
        auto next = balance::width::postClaim(v, o.action);
        h = next.hand;
        p = next.packs;
    } else if (o.action.find("BU ") == 0) {
        int t = parse(o.action.substr(3));
        if (h[t] == 1) {
            --h[t];
            for (auto &m : p)
                if (m.tile == t && m.type == 2)
                    m.type = 3;
        } else {
            h[t] -= v.actor == v.seat ? 4 : 3;
            p.push_back({3, t, 1});
        }
    }
    if (o.discard >= 0)
        --h[o.discard];
    return estimate(h, p, pool);
}
inline vector<string> rank(const View &v, const vector<Balance> &arms) {
    if (accept::offered(v)) {
        vector<Balance> pass;
        for (auto &w : arms) {
            Balance b{6, w[7], 0, 0, 0, 0, 12};
            b[23] = 572;
            pass.push_back(b);
        }
        return accept::select(v, pass);
    }
    auto list = balance::diverse::nominations(v);
    if (list.empty())
        return vector<string>(arms.size(), b14(v).action);
    if (list.size() == 1)
        return vector<string>(arms.size(), list.front().action);
    vector<string> result(arms.size());
    vector<float> best(arms.size(), -1.e9);
    plans::Supply pool(v);
    for (auto &o : list) {
        auto z = project(v, o, pool);
        for (size_t i = 0; i < arms.size(); i++) {
            auto &w = arms[i];
            if (!o.known && !w[5])
                continue;
            float time = std::min(1.f, .05f * (v.left[0] + 1));
            float scale = w[4] * .01f * time;
            float value = o.value + .01f * (w[1] * z.pungs.value(scale) + w[2] * z.flush.value(scale) +
                                            w[3] * z.pairs.value(scale) - (o.known ? 0 : w[6]) -
                                            w[8] * o.x[4] - w[9] * o.x[5]);
            if (value > best[i]) {
                best[i] = value;
                result[i] = o.action;
            }
        }
    }
    return result;
}
} // namespace mingju::regional::targets
