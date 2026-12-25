#pragma once
#include "distance.hpp"
namespace mingju::regional::reach {
using Features = array<float, 256>;
inline Features profile(const View &v, const Decision &q) {
    if (!q.changed())
        throw std::logic_error("missing intervention");
    auto rows = actor::Observation(v).choices();
    Features x{};
    size_t pos = 0;
    auto add = [&](float y) { x.at(pos++) = y; };
    for (auto j : {q.chosen, q.other}) {
        auto &r = rows[j];
        for (int i = 0; i < 96; i++)
            add(r[i]);
        for (int i = 192; i < 200; i++)
            add(r[i]);
        for (float z : transition::estimate(r, 794))
            add(z);
    }
    for (auto j : {q.chosen, q.other}) {
        auto &p = q.metric[j];
        for (int i = 0; i < 3; i++) {
            add(p.distance[i]);
            add(std::log1p(p.mass[i] * 100));
        }
        add(p.steps);
        add(actor::forward(rows[j], 785)[0]);
    }
    int pairs = 0, trip = 0, eye = 0, suits[3]{};
    for (int t = 0; t < 27; t++) {
        pairs += v.hand[t] == 2;
        trip += v.hand[t] >= 3;
        eye += v.hand[t] >= 2 && t % 3 == 1;
        suits[t / 9] += v.hand[t];
    }
    for (float z : {float(pairs), float(trip), float(eye), float(*std::max_element(suits, suits + 3)),
                    float(v.packs.size()), float(v.left[0]), float(v.phase == "DISCARD"),
                    float(v.phase == "PLAY"), float(v.seat == 0), float((v.seat + 4 - v.actor) % 4),
                    float(q.metric[q.other].family == 0), float(q.metric[q.other].family == 1),
                    float(q.metric[q.other].family == 2), q.risk, q.extra, q.prior})
        add(z);
    if (pos != x.size())
        throw std::logic_error("width");
    return x;
}
} // namespace mingju::regional::reach
