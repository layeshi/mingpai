#pragma once
#include "regional.hpp"
#include <algorithm>
#include <random>
#include <stdexcept>
namespace mingju::regional::training {
using Game = Table;
// Initial hands come from the back, draws from the back, replacements from
// index two. An unfinished upgrade at ROB has not consumed a replacement yet.
inline Game replicate(const Game &g, const vector<int> &wall, const vector<Replies> &prefix,
                      std::mt19937 &gen) {
    int replacements = 0;
    for (int s = 0; s < 4; s++)
        for (auto p : g.view(s).packs)
            replacements += p.type == 3;
    int left = g.view(0).left[0];
    if (left < 0 || left + replacements > 54)
        throw std::logic_error("invalid remaining tiles");
    vector<int> w = wall;
    vector<int> stock{w[0], w[1]};
    auto begin = w.begin() + 2 + replacements;
    stock.insert(stock.end(), begin, begin + left);
    std::shuffle(stock.begin(), stock.end(), gen);
    w[0] = stock[0];
    w[1] = stock[1];
    std::copy(stock.begin() + 2, stock.end(), begin);
    Game h(false, w);
    for (auto &r : prefix)
        h.advance(r);
    if (h.events() != g.events() || h.scores() != g.scores())
        throw std::logic_error("different history");
    for (int s = 0; s < 4; s++) {
        auto a = g.view(s), b = h.view(s);
        if (a.hand != b.hand || a.visible != b.visible || a.exposed != b.exposed ||
            a.legal != b.legal || a.tile != b.tile || a.actor != b.actor || a.phase != b.phase ||
            a.left != b.left || a.river.tile != b.river.tile)
            throw std::logic_error("changed past");
    }
    return h;
}
} // namespace mingju::regional::training
