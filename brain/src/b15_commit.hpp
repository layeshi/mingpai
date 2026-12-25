#pragma once
#include "b15_mates_rank.hpp"
#include "b15_duel.hpp"
#include "b15_flush.hpp"
namespace mingju::regional::commit {
inline constexpr Balance parent{6, 3, 100, 600, 0, 0, 100, 0, 0, 0, 0, 0,
                                0, 0, 0,   0,   0, 0, 0,   0, 0, 0, 0, 691};
inline string alternative(const View &v, const string &base) {
    if (!pace::eligible(v) || !duel::usable(base))
        return base;
    flush::Route route(v);
    if (route.suit < 0 || route.cards < 7 || !route.off || route.pairs >= 4)
        return base;
    auto q = flush::consider(v, base);
    if (q.move == base || q.path.need > 15 - route.cards || q.left < 4 * q.path.need || q.risk > .08f)
        return base;
    return q.move;
}
inline targets::Row encode(const View &v, const string &base, const string &next) {
    auto a = duel::profile(v, base), b = duel::profile(v, next);
    auto time = infer<8>(pace::encode(v), pace::csPace);
    flush::Route route(v);
    auto path = flush::distance(v, route.suit);
    targets::Row x{};
    int j = 0;
    auto add = [&](float q) { x.at(j++) = q; };
    for (auto &f : {a, b})
        for (auto q : f)
            add(q);
    for (float t : time)
        add(t);
    for (float t : {v.left[0] / 54.f, route.cards / 14.f, route.pairs / 6.f, route.off / 7.f,
                    v.packs.size() / 4.f, path.need / 7.f, std::log1p(float(path.breadth)),
                    float(v.phase == "DISCARD")})
        add(t);
    plans::Supply pool(v);
    for (int i = 0; i < 9; i++) {
        int t = 9 * route.suit + i;
        for (float q :
             {v.hand[t] / 4.f, pool.n[t] / 4.f, pool.draw[t], pool.give[t], pool.chi[t], pool.fast[t]})
            add(q);
    }
    for (int i = 7; i <= 12; i++)
        add(route.cards >= i);
    for (int i = 1; i <= 4; i++)
        add(path.need <= i);
    add(v.actor != v.seat);
    add(v.tile >= 0 && v.tile / 9 == route.suit);
    add(v.seat == 0);
    add(v.phase == "PLAY");
    for (float s : {route.off / 7.f, time[2]})
        for (int i = 0; i < 14; i++)
            add(s * (b[i] - a[i]));
    if (j != 256)
        throw std::logic_error("suit decision width");
    return x;
}
} // namespace mingju::regional::commit
