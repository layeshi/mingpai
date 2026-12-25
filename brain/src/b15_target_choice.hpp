#pragma once
#include "b15_target_rank.hpp"
namespace mingju::regional::targets {
using Row = array<float, 256>;
inline constexpr Balance original{6, 90, 70, 100, 100, 0, 0, 1, 0, 0, 0, 0,
                                  0, 0,  0,  0,   0,   0, 0, 0, 0, 0, 0, 591};
struct Move {
    string action;
    array<float, 32> terms{};
    bool known;
    int discard = -1;
};
inline vector<Move> assess(const View &v) {
    auto list = balance::diverse::nominations(v);
    if (list.empty())
        return {};
    if (list.size() == 1)
        return {{list.front().action, {}, true}};
    plans::Supply pool(v);
    vector<Move> result;
    for (auto &o : list) {
        auto z = project(v, o, pool);
        float scale = std::min(1.f, .05f * (v.left[0] + 1));
        auto &x = o.x;
        Move m{o.action, {}, o.known, o.discard};
        auto &f = m.terms;
        int n = 0;
        auto add = [&](float q) { f.at(n++) = q; };
        add(o.value + .01f * (90 * z.pungs.value(scale) + 70 * z.flush.value(scale) +
                              100 * z.pairs.value(scale)));
        add(o.value);
        for (auto *r : {&z.pungs, &z.flush, &z.pairs}) {
            add(r->value(scale));
            for (int i = 1; i <= 4; i++)
                add(std::log1p(r->sum[i]));
        }
        for (int k : {4, 5, 6, 7, 27, 28, 29, 30, 31, 73, 74, 88, 89, 161})
            add(x[k]);
        add(o.known);
        if (n != 32)
            throw std::logic_error("width");
        result.push_back(m);
    }
    std::stable_sort(result.begin(), result.end(), [](auto &a, auto &b) {
        return a.known != b.known ? a.known : a.terms[0] > b.terms[0];
    });
    return result;
}
inline vector<int> choices(const vector<Move> &list) {
    vector<int> ids;
    for (int mode = 0; mode < 10; mode++) {
        int which = 0;
        float best = -1.e9;
        for (int k = 0; k < int(list.size()); k++) {
            auto &m = list[k];
            if (!m.known && mode < 6)
                continue;
            auto &x = m.terms;
            float value = x[0];
            switch (mode) {
            case 0:
                value = x[1];
                break;
            case 1:
                value += 1.5f * x[2];
                break;
            case 2:
                value += 1.5f * x[7];
                break;
            case 3:
                value += 2 * x[12];
                break;
            case 4:
            case 7:
                value -= 5 * x[17] + 7 * x[18];
                break;
            case 5:
            case 8:
                value += 2 * x[21];
                break;
            case 9:
                value += 2 * x[22] + 3 * x[24];
                break;
            }
            if (!m.known)
                value -= .09f;
            if (value > best) {
                which = k;
                best = value;
            }
        }
        if (which && std::find(ids.begin(), ids.end(), which) == ids.end())
            ids.push_back(which);
    }
    return ids;
}
inline Row difference(const View &v, const Move &a, const Move &b) {
    auto &x = a.terms;
    auto &y = b.terms;
    Row q{};
    int j = 0;
    float high = std::max(x[22], y[22]);
    float danger = std::max(x[17], y[17]);
    for (float s : {1.f, v.left[0] / 54.f, std::clamp(6 * high, 0.f, 1.f),
                    std::clamp(9 * danger, 0.f, 1.f), float(v.packs.size()) / 4, std::max(x[21], y[21]),
                    std::max(x[26], y[26]), std::max(x[27], y[27])}) {
        for (int i = 0; i < 32; i++)
            q.at(j++) = (y[i] - x[i]) * s;
    }
    q[224] = v.actor != v.seat;
    return q;
}
} // namespace mingju::regional::targets
