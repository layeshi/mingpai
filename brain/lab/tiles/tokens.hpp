#pragma once
#include "../../src/b15_legal.hpp"
namespace mingju::regional::tiles {
using Board = array<array<float, 32>, 27>;
inline Board encode(const View &v, const plans::Supply &pool) {
    Board rows{};
    for (int t = 0; t < 27; t++) {
        auto &x = rows[t];
        int j = 0;
        auto add = [&](float f) { x.at(j++) = f; };
        for (int k = 0; k < 5; k++)
            add(v.hand[t] == k);
        for (int k = 0; k < 5; k++)
            add(v.visible[t] == k);
        for (int r = 0; r < 4; r++) {
            int s = (v.seat + r) % 4;
            add(v.discarded[s][t] / 2.f);
            add(v.exposed[s][t] / 3.f);
            int age = 0;
            float recent = 0;
            for (int k = v.river.size - 1; k >= 0; k--) {
                int id = v.river.tile[k];
                if (id / 27 != s)
                    continue;
                if (id % 27 == t) {
                    recent = 1.f / (1 + age);
                    break;
                }
                ++age;
            }
            add(recent);
        }
        for (float f : {pool.draw[t] * 12, pool.give[t] * 12, pool.fast[t] * 12,
                        pool.chi[t] * 12, pool.risk[t] * 5, float(v.tile == t),
                        float(t % 3 == 1), float(t % 9 == 0 || t % 9 == 8), (t % 9) / 8.f,
                        (t / 9) / 2.f})
            add(f);
        if (j != 32)
            throw std::logic_error("tile feature count");
    }
    return rows;
}
inline int tileOf(const View &v, const string &action) {
    auto pos = action.find(' ');
    int t = pos == string::npos ? v.tile : parse(action.substr(pos + 1));
    if (t < 0 || t >= 27)
        throw std::logic_error("not a tile decision");
    return t;
}
} // namespace mingju::regional::tiles
