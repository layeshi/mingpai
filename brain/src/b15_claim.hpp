#pragma once
#include "regional.hpp"
#include <algorithm>
#include <stdexcept>
namespace mingju::regional::balance::width {
// Report the response and assumed discard in the original-width score.
string planned(const View &v, int &discard);
inline bool call(const string &op) { return op == "PENG" || op.compare(0, 4, "CHI ") == 0; }
// The conditional view if this legal call wins priority. The offered tile
// is already in visible. Only the two tiles taken from this hand are added.
inline View postClaim(const View &v, const string &op) {
    if (!call(op) || v.phase != "PLAY" || v.actor == v.seat ||
        std::find(v.legal.begin(), v.legal.end(), op) == v.legal.end())
        throw std::invalid_argument("not a legal claim");
    auto w = v;
    bool chi = op != "PENG";
    int center = chi ? parse(op.substr(4)) : v.tile;
    bool used = false;
    for (int k = -1; k <= 1; k++) {
        int tile = center + (chi ? k : 0);
        ++w.exposed[w.seat][tile];
        if (!used && tile == v.tile) {
            used = true;
            continue;
        }
        if (--w.hand[tile] < 0)
            throw std::logic_error("missing claim tile");
        ++w.visible[tile];
    }
    w.packs.push_back({chi ? 1 : 2, center, 1});
    w.actor = w.seat;
    w.phase = w.request = "DISCARD";
    w.tile = -1;
    w.fan = {};
    w.legal.clear();
    for (int t = 0; t < 27; t++)
        if (w.hand[t])
            w.legal.push_back("PLAY " + code(t));
    if (!used || w.legal.empty())
        throw std::logic_error("empty follow-up");
    return w;
}
} // namespace mingju::regional::balance::width
