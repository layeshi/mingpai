#pragma once
#include "b15_supply.hpp"
#include "b15_pace_rank.hpp"
namespace mingju::regional::mates {
#include "csMates.inc"
using Input = array<float, 216>;
struct State {
    array<float, 8> future;
    plans::Supply pool;
    explicit State(const View &v) : future(infer<8>(pace::encode(v), pace::csPace)), pool(v) {}
    Input encode(const View &v, int t) const {
        Input x{};
        auto base = balance::availability(v, t);
        std::copy(base.begin(), base.end(), x.begin());
        std::copy(future.begin(), future.end(), x.begin() + 192);
        int j = 200;
        auto add = [&](float a) { x.at(j++) = a; };
        int pairs = 0, trips = 0, own = 0;
        for (int k = 0; k < 27; k++) {
            pairs += v.hand[k] == 2;
            trips += v.hand[k] >= 3;
            if (k / 9 == t / 9)
                own += v.hand[k];
        }
        for (float a : {pool.draw[t], pool.give[t], pool.fast[t], pool.chi[t], pool.risk[t],
                        float(v.hand[t]), float(pool.n[t]), v.left[0] / 54.f, float(t % 3 == 1),
                        float(t % 9 == 0 || t % 9 == 8), pairs / 6.f, trips / 4.f, v.packs.size() / 4.f,
                        own / 14.f, float(v.phase == "DISCARD"), float(t % 9)})
            add(a);
        if (j != 216)
            throw std::logic_error("mate features");
        return x;
    }
};
} // namespace mingju::regional::mates
