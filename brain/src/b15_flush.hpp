#pragma once
#include "b15_horizon.hpp"
#include "b15_claim.hpp"
namespace mingju::regional::flush {
inline bool enabled(const Balance &w) { return w[23] == 681; }
struct Route {
    int suit = -1, cards = 0, pairs = 0, off = 0;
    explicit Route(const View &v) {
        int by[3]{};
        bool chow = false;
        for (auto &p : v.packs) {
            if (suit != -1 && suit != p.tile / 9) {
                suit = -1;
                return;
            }
            suit = p.tile / 9;
            by[suit] += 3;
            chow |= p.type == 1;
            pairs += p.type != 1;
        }
        for (int t = 0; t < 27; t++) {
            by[t / 9] += v.hand[t];
            pairs += v.hand[t] >= 2;
        }
        if (chow)
            pairs = 0;
        if (suit < 0)
            suit = std::max_element(by, by + 3) - by;
        cards = by[suit];
        off = by[0] + by[1] + by[2] - cards;
    }
};
struct Path {
    int need = 15;
    int breadth = 0;
};
// Number of additional tiles required. Tile sets exceeding the number
// of available copies are not included even for a partial shape.
inline Path distance(const View &v, int suit) {
    targets::Bits held = 0, available = 0;
    for (int i = 0; i < 9; i++) {
        int t = suit * 9 + i;
        held |= targets::copies(i, v.hand[t]);
        available |= targets::copies(i, 4 - v.visible[t]);
    }
    static const targets::Flushes catalogue;
    Path path;
    for (auto mask : catalogue.masks[4 - v.packs.size()]) {
        if (mask & ~available)
            continue;
        int d = __builtin_popcountll(mask & ~held);
        if (d < path.need)
            path = {d, 1};
        else
            path.breadth += d == path.need;
    }
    return path;
}
struct Proposal {
    string move;
    int cards = 0, pairs = 0, left = 0;
    Path path{};
    float risk = 0;
    bool draw = false, accept = false;
};
inline Proposal consider(const View &v, const string &base) {
    Proposal q{base};
    if (v.fan.total || v.phase == "START" || v.left[0] < 2 || base.find("BU ") == 0 ||
        base.find("OPEN ") == 0)
        return q;
    Route route(v);
    int suit = route.suit;
    if (suit < 0 || route.cards < 6 || !route.off)
        return q;
    q.cards = route.cards;
    q.pairs = route.pairs;
    q.left = v.left[0];
    if (v.actor == v.seat) {
        if (base.find("PLAY ") != 0 || parse(base.substr(5)) / 9 != suit)
            return q;
        q.draw = true;
        float best = 1.e9f;
        for (auto &a : v.legal) {
            if (a.find("PLAY ") != 0)
                continue;
            int t = parse(a.substr(5));
            if (t / 9 == suit)
                continue;
            auto r = balance::jointPrediction(v, a);
            float cost = r[0] + 2 * r[1] + .05f * r[4] + .03f * (v.hand[t] >= 2);
            if (cost < best) {
                best = cost;
                q.move = a;
                q.risk = r[0];
            }
        }
        if (q.move != base)
            q.path = distance(v, suit);
    } else if (v.phase == "PLAY") {
        if (v.tile / 9 != suit && balance::width::call(base)) {
            q.move = "PASS";
            q.path = distance(v, suit);
        } else if (v.tile / 9 == suit && base == "PASS") {
            auto start = distance(v, suit);
            for (auto &a : v.legal)
                if (balance::width::call(a)) {
                    auto after = balance::width::postClaim(v, a);
                    auto next = distance(after, suit);
                    if (next.need >= start.need)
                        continue;
                    if (next.need > q.path.need ||
                        (next.need == q.path.need && next.breadth <= q.path.breadth))
                        continue;
                    q.path = next;
                    q.move = a;
                    q.accept = true;
                }
        }
    }
    return q;
}
inline vector<string> select(const View &v, const vector<Balance> &arms) {
    auto base = balanceAction(v, horizon::parent).action;
    vector<string> result(arms.size(), base);
    auto q = consider(v, base);
    if (q.move == base || q.path.need > 8)
        return result;
    for (size_t i = 0; i < arms.size(); i++) {
        auto &w = arms[i];
        if (!w[1] || q.cards < w[1] || q.pairs > w[2] || q.left < w[3] * q.path.need ||
            q.risk > .001f * w[4])
            continue;
        if ((q.draw && !(w[5] & 1)) || (!q.draw && !q.accept && !(w[5] & 2)) ||
            (q.accept && !(w[5] & 4)))
            continue;
        if (q.path.need > 14 - q.cards + w[6])
            continue;
        result[i] = q.move;
    }
    return result;
}
} // namespace mingju::regional::flush
