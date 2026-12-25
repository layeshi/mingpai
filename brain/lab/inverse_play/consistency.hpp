#pragma once
#include "../../src/b15_shape_draw.hpp"
#include "regional.hpp"
namespace mingju::regional::inverse_play {
// A proposed hand, the public river, and visible packs suffice. No hidden
// draw is reconstructed: all legal discards are compared without a draw flag.
struct Last {
    int tile = -1;
    vector<Pack> packs;
    explicit Last(const array<belief::Input, 27> &x) {
        if (x[0][14])
            tile = std::lround(x[0][15] * 26);
        for (int t = 0; t < 27; t++) {
            if ((x[t][14] > 0) != (tile >= 0) || (tile >= 0 && (bool(x[t][16]) != (tile == t))))
                throw std::logic_error("last discard");
            int n = std::lround(x[t][170 + 6 * (t % 9) + 2] * 4);
            if (n == 3 || n == 4)
                packs.push_back({n == 4 ? 3 : 2, t, 1});
            else if (n)
                throw std::logic_error("ambiguous pack");
        }
    }
    bool agrees(const belief::Cards &h) const {
        if (tile < 0)
            return true;
        View u{};
        u.phase = u.request = "DISCARD";
        u.tile = -1;
        u.packs = packs;
        std::copy(h.begin(), h.end(), u.hand.begin());
        if (++u.hand.at(tile) > 4)
            return false;
        for (int t = 0; t < 27; t++)
            if (u.hand[t])
                u.legal.push_back("PLAY " + code(t));
        return choose(u, -1).action == "PLAY " + code(tile);
    }
};
} // namespace mingju::regional::inverse_play
