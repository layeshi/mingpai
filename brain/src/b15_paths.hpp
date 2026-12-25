#pragma once
#include "b15_commit.hpp"
#include "b15_pungs_rank.hpp"
namespace mingju::regional::paths {
inline constexpr Balance preserve{6,  3,  100, 600, 0, 0,  100, 0,  0,  3,   4, 6,
                                  -1, -3, 9,   5,   6, -4, 2,   12, 16, 176, 1, 741};
inline constexpr Balance speed{6,    0,   0,  0,   0,  0,  0, 0, 0, 0, 0, 240,
                               -145, 115, 10, -90, 60, 90, 0, 0, 0, 0, 0, 698};
inline bool eligible(const View &v) {
    return v.lack[v.seat] < 0 && v.packs.empty() && v.left[0] >= 16 && v.legal.size() > 1 &&
           (v.phase == "PLAY" || v.phase == "DRAW") &&
           std::all_of(v.legal.begin(), v.legal.end(), duel::usable);
}
struct Branch {
    string move;
    targets::Row x;
    bool valid = false;
};
struct Choice {
    string parent;
    array<Branch, 2> options{};
};
inline targets::Row encode(const View &v, const string &base, const string &next, bool fast) {
    auto a = duel::profile(v, base), b = duel::profile(v, next);
    auto time = infer<8>(pace::encode(v), pace::csPace);
    targets::Row x{};
    int j = 0;
    auto add = [&](float q) { x.at(j++) = q; };
    for (auto &f : {a, b})
        for (float q : f)
            add(q);
    for (float q : time)
        add(q);
    int suit[3]{}, pair = 0, trip = 0, eye = 0;
    for (int t = 0; t < 27; t++) {
        suit[t / 9] += v.hand[t];
        pair += v.hand[t] == 2;
        trip += v.hand[t] >= 3;
        eye += v.hand[t] >= 2 && t % 3 == 1;
    }
    for (float q : {v.left[0] / 54.f, float(pair), float(trip), float(eye),
                    float(*std::max_element(suit, suit + 3)), float(v.actor != v.seat),
                    float(v.seat == 0), float(v.tile >= 0 && v.tile % 3 == 1)})
        add(q);
    for (float s : {1.f, std::clamp(8 * std::max(a[16], b[16]), 0.f, 1.f)})
        for (int k = 0; k < 32; k++)
            add(s * (b[k] - a[k]));
    add(fast);
    for (auto &op : {base, next}) {
        int t = op.find("PLAY ") == 0 ? parse(op.substr(5)) : -1;
        auto f = closed::Opening(v, targets::Move{op, {}, true, t});
        for (float z : f.terms)
            add(z);
    }
    for (int k = 0; k < 11; k++)
        add(time[2] * (b[k] - a[k]));
    if (j != 256)
        throw std::logic_error("route choice width");
    return x;
}
inline Choice options(const View &v) {
    Choice result;
    if (!eligible(v)) {
        result.parent = balanceAction(v, commit::parent).action;
        return result;
    }
    auto a = balanceMoves(v, {commit::parent, preserve, speed});
    result.parent = a[0];
    for (int i = 0; i < 2; i++) {
        if (a[i + 1] == a[0])
            continue;
        result.options[i] = {a[i + 1], encode(v, a[0], a[i + 1], i == 1), true};
    }
    return result;
}
} // namespace mingju::regional::paths
