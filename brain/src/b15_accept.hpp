#pragma once
#include "b15_plans.hpp"
#include "b15_waits.hpp"
#include "b15_pursuit.hpp"
namespace mingju::regional::accept {
using Input = array<float, 256>;
inline bool offered(const View &v) {
    return v.lack[v.seat] < 0 && v.phase == "PLAY" && v.actor != v.seat && v.left[0] > 0 &&
           std::find(v.legal.begin(), v.legal.end(), "HU") != v.legal.end();
}
inline Input encode(const View &v) {
    plans::Supply pool(v);
    auto h = pool.describe(v, v.hand, v.packs);
    Input x{};
    std::copy(h.begin(), h.end(), x.begin());
    int j = 216;
    auto add = [&](float q) { x.at(j++) = q; };
    auto mask = waits::State(v.hand, v.packs).masks();
    // The wait mask describes shape alone. In cs-v2, winning on the
    // dealer's first discard (地胡) also upgrades an ordinary hand.
    bool earth = v.gold && v.phase == "PLAY" && v.actor == v.dealer && v.river.size == 1 &&
                 v.fan.total == 6 &&
                 std::none_of(v.exposed[v.dealer].begin(), v.exposed[v.dealer].end(),
                              [](int n) { return n != 0; });
    if (!(mask.win & (1u << v.tile)) || (bool(mask.high & (1u << v.tile)) || earth) != (v.fan.total >= 6))
        throw std::logic_error("inconsistent legal win");
    auto current = infer<8>(h, balance::csB14After);
    for (auto a : current)
        add(a);
    int gap = (v.seat + 4 - v.actor) % 4;
    int draws = v.left[0] < gap ? 0 : 1 + (v.left[0] - gap) / 4;
    float need = v.fan.total;
    add(need > 1);
    add(draws / 14.f);
    add(gap / 3.f);
    add(v.seat == 0);
    add(v.hand[v.tile] / 3.f);
    add(v.visible[v.tile] / 4.f);
    int copies = 0, bigCopies = 0, types = 0;
    float draw = 0, give = 0, fast = 0, large = 0, bigGive = 0, bigFast = 0;
    for (int t = 0; t < 27; t++)
        if ((mask.win & (1u << t)) && pool.n[t]) {
            ++types;
            copies += pool.n[t];
            draw += pool.draw[t];
            give += pool.give[t];
            fast += pool.fast[t];
            if (mask.high & (1u << t)) {
                bigCopies += pool.n[t];
                large += pool.draw[t];
                bigGive += pool.give[t];
                bigFast += pool.fast[t];
            }
        }
    for (float a :
         {copies / 8.f, bigCopies / 8.f, types / 4.f, draw, give, fast, large, bigGive, bigFast})
        add(a);
    float threat = 0;
    for (int i = 0; i < 27; i++)
        threat += pool.risk[i] / 27;
    add(threat);
    for (int s = 1; s <= 3; s++) {
        auto &p = v.exposed[(v.seat + s) % 4];
        int n = std::accumulate(p.begin(), p.end(), 0);
        add(n / 12.f);
        add(n >= 9);
    }
    for (float turns : {1.f, 3.f, 5.f, 8.f, 14.f}) {
        float time = std::min(float(draws), turns);
        float claim = 1.5f * (give + fast);
        float rate = draw + claim;
        float share = (1 - std::exp(-time * rate)) / std::max(rate, .00001f);
        add(share * rate);
        add(share * (3 * draw + claim + 5 * (3 * large + 1.5f * (bigGive + bigFast))) / need);
    }
    if (j != 256)
        throw std::logic_error("accept features");
    return x;
}
} // namespace mingju::regional::accept
