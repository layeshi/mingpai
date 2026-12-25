#pragma once
#include "../../src/b15_commit.hpp"
#include "../continue_win/input.hpp"
namespace mingju::regional::suit_choice {
struct Choice {
    string alt;
    int mode = 0, cards = 0, suit = -1;
    Choice(const View &v, const string &base) {
        if (v.lack[v.seat] >= 0 || v.legal.size() < 2 || v.left[0] <= 0 || v.fan.total > 0 ||
            (v.phase != "PLAY" && v.phase != "DRAW" && v.phase != "DISCARD"))
            return;
        for (auto &a : v.legal)
            if (!duel::usable(a))
                return;
        flush::Route route(v);
        suit = route.suit;
        cards = route.cards;
        if (suit < 0 || cards < 6)
            return;
        if (v.actor == v.seat &&
            (base.find("PLAY ") != 0 || parse(base.substr(5)) / 9 != suit || !route.off))
            return;
        alt = b14(v).action;
        if (alt == base)
            return;
        if (v.actor == v.seat) {
            if (alt.find("PLAY ") == 0 && parse(alt.substr(5)) / 9 != suit)
                mode = 1;
        } else if (v.tile / 9 == suit && base == "PASS" && balance::width::call(alt))
            mode = 2;
        else if (v.tile / 9 != suit && alt == "PASS" && balance::width::call(base))
            mode = 3;
    }
};
using Input = array<float, 288>;
inline Input encode(const View &v, const string &base, const Choice &q) {
    auto original = commit::encode(v, base, q.alt);
    Input x{};
    std::copy(original.begin(), original.end(), x.begin());
    auto rows = actor::Observation(v).choices();
    int j = 256;
    for (auto &op : {base, q.alt}) {
        size_t pos = std::find(v.legal.begin(), v.legal.end(), op) - v.legal.begin();
        auto &row = rows.at(pos);
        auto p = transition::estimate(row, 794);
        for (float f : p)
            x.at(j++) = f;
        x.at(j++) = actor::forward(row, 785)[0];
        x.at(j++) = transition::score(p, later::fixed, 0, false);
    }
    for (int i = 0; i < 9; i++)
        x.at(j++) = v.hand[q.suit * 9 + i] / 4.f;
    for (int i = 1; i <= 3; i++)
        x.at(j++) = q.mode == i;
    return x;
}
} // namespace mingju::regional::suit_choice
