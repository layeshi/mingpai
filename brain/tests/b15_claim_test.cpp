#include "../src/b15_claim.hpp"
#include "practice.hpp"
#include <iostream>
using namespace mingju;
using namespace mingju::regional;
void require(bool valid) {
    if (!valid)
        throw std::logic_error("claim projection disagrees with judge");
}
void same(const View &v, const View &w) {
    require(v.seat == w.seat && v.actor == w.actor && v.phase == w.phase && v.request == w.request &&
            v.tile == w.tile && v.hand == w.hand && v.visible == w.visible && v.left == w.left &&
            v.legal == w.legal && v.packs.size() == w.packs.size() && v.fan.total == w.fan.total &&
            v.discarded == w.discarded && v.exposed == w.exposed && v.lack == w.lack &&
            v.retired == w.retired && v.lastDiscard == w.lastDiscard && v.lastTurn == w.lastTurn &&
            v.river.tile == w.river.tile && v.river.size == w.river.size &&
            v.previousLiability == w.previousLiability && v.exchanged.sent == w.exchanged.sent &&
            v.exchanged.received == w.exchanged.received);
    for (size_t i = 0; i < v.packs.size(); i++) {
        auto a = v.packs[i], b = w.packs[i];
        require(a.type == b.type && a.tile == b.tile && a.offer == b.offer);
    }
}
int main() {
    for (bool sc : {false, true}) {
        int pung = 0, chow = 0, chosen = 0, different = 0;
        for (int i = 0; i < 128; i++) {
            regional::Table g(sc, shuffleWall(108, (sc ? 4800 : 4600) + i));
            while (!g.done()) {
                Replies r;
                for (int s = 0; s < 4; s++) {
                    auto v = g.view(s);
                    r[s] = choose(v, v.lack[s]).action;
                    if (std::any_of(v.legal.begin(), v.legal.end(), balance::width::call)) {
                        int t = -1;
                        auto action = balance::width::planned(v, t);
                        if (balance::width::call(action)) {
                            require(t >= 0 && t < 27);
                            auto next = balance::width::postClaim(v, action);
                            ++chosen;
                            int ignored;
                            different += balance::width::planned(next, ignored) != "PLAY " + code(t);
                        }
                    }
                    for (auto &op : v.legal)
                        if (balance::width::call(op)) {
                            auto expected = balance::width::postClaim(v, op);
                            auto copy = g;
                            Replies claim{"PASS", "PASS", "PASS", "PASS"};
                            claim[s] = op;
                            copy.advance(claim);
                            same(expected, copy.view(s));
                            if (op == "PENG")
                                pung++;
                            else
                                chow++;
                        }
                }
                g.advance(r);
            }
        }
        require(pung > 0 && (sc ? chow == 0 : chow > 0));
        std::cout << (sc ? "sc" : "cs") << " pong " << pung << " chow " << chow << " selected "
                  << chosen << " different " << different << std::endl;
    }
}
