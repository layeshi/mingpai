// Exercise a real pung and chow where the negative score sentinel used to suppress reranking.
#include "b15.hpp"
#include "practice.hpp"
#include "regional.hpp"
#include <algorithm>
#include <iostream>
#include <stdexcept>
using namespace mingju;
using namespace mingju::regional;
void check(bool x) {
    if (!x)
        throw std::logic_error("post-claim discard regression");
}
void replay(int seed, int type) {
    Balance base{6, 3, 100, 600, 0, 0, 100};
    base[23] = 691;
    Balance corrected{6, 4};
    corrected[23] = 722;
    Balance learned{6, 1, 85, 165, 300, 25, 0, 120};
    learned[23] = 722;
    Balance disabled{6};
    disabled[23] = 722;
    int seat = seed % 4;
    // These historical divergence seeds are specific to the cs-v1 trajectories.
    regional::Table g(false, shuffleWall(108, seed), Changsha::Legacy);
    bool changed = false;
    while (!g.done()) {
        auto v = g.view(seat);
        Replies r;
        for (int i = 0; i < 4; i++)
            r[i] = i == seat ? balanceAction(v, base).action : choose(g.view(i), -1).action;
        if (v.actor == seat && v.phase == "DISCARD" && v.legal.size() > 1) {
            check(v.fan.total < 0 &&
                  std::all_of(
                      v.legal.begin(), v.legal.end(), [](auto &op) { return op.find("PLAY ") == 0; }));
            auto u = v;
            u.fan.total = 0;
            auto actions = balanceMoves(v, {disabled, corrected, learned});
            check(actions[0] == r[seat]);
            check(actions[1] == balanceAction(u, base).action);
            check(actions[2] == balanceAction(u, learned).action);
            check(actions[2] == balanceAction(v, learned).action);
            for (auto &op : actions)
                check(std::find(v.legal.begin(), v.legal.end(), op) != v.legal.end());
            if (v.packs.back().type == type && actions[0] != actions[1])
                changed = true;
        } else {
            check(balanceAction(v, learned).action == r[seat]);
        }
        g.advance(r);
    }
    check(changed);
}
int main() {
    replay(141950003, 2);
    replay(141950071, 1);
    std::cout << "checked chow and pung decisions\n";
}
