#include "regional.hpp"
#include "../lab/cs_outcome.hpp"
#include "../src/b15_waits.hpp"
#include <algorithm>
#include <iostream>
#include <numeric>
#include <stdexcept>

using namespace mingju::regional;
using Game = mingju::regional::Table;
#define CHECK(...)                                                                                      \
    do {                                                                                                \
        if (!(__VA_ARGS__)) throw std::logic_error(#__VA_ARGS__);                                       \
    } while (false)
namespace {
const Replies pass{"PASS", "PASS", "PASS", "PASS"};
const vector<int> small{0, 1, 2, 3, 4, 5, 10, 11, 12, 15, 16, 17, 13};
struct Deal {
    vector<int> w = vector<int>(108, -1);
    Counts n{};
    void set(int i, int t) {
        CHECK(w.at(i) == -1 && ++n.at(t) <= 4);
        w[i] = t;
    }
    void hand(int seat, const vector<int> &h) {
        CHECK(h.size() == 13);
        int i = 107 - seat * 13;
        for (int t : h)
            set(i--, t);
    }
    Game game(int dealer = 0) {
        int j = 0;
        for (int i = 0; i < 108; ++i)
            if (w[i] < 0) {
                while (n.at(j) == 4)
                    ++j;
                set(i, j);
            }
        return Game(false, w, Changsha::Gold, dealer);
    }
};
Counts cards(const vector<int> &ts) {
    Counts h{};
    for (int t : ts)
        ++h[t];
    return h;
}
bool has(const Game &g, int s, const string &a) {
    auto v = g.view(s);
    return std::find(v.legal.begin(), v.legal.end(), a) != v.legal.end();
}
void move(Game &g, int s, string op) {
    auto r = pass;
    r[s] = op;
    g.advance(r);
}
void check(const Game &g, Seats expected) {
    CHECK(g.done());
    CHECK(g.scores() == expected);
    Seats actual{};
    for (auto &p : g.transfers()) {
        actual[p.from] -= p.amount;
        actual[p.to] += p.amount;
    }
    CHECK(actual == expected);
}
void hands() {
    vector<Pack> p{{1, 1, 1}, {1, 22, 1}, {2, 15, 1}, {2, 8, 1}};
    auto h = cards({14, 14});
    CHECK(points(h, p, -1, false) == 0 && points(h, p, -1) == 6);
    CHECK(waits::State(cards({14}), p).masks().high & (1u << 14));
    p.back() = {3, 8, 0};
    CHECK(points(h, p, -1) == 0);
    auto all = cards({1, 1, 4, 7, 10, 10, 13, 13, 16, 19, 19, 22, 22, 25});
    CHECK(points(all, {}, -1) == 6 && points(all, {}, -1, false) == 0);
    all[4]--;
    all[3]++;
    CHECK(points(all, {}, -1) == 0);
    CHECK(handScore(cards({0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6}), {}, -1) == 12);
    CHECK(handScore(cards({1, 1, 1, 4, 4, 4, 10, 10, 10, 13, 13, 13, 25, 25}), {}, -1) == 12);
    CHECK(openingKinds(cards({0, 0, 0, 0, 2, 2, 2, 12, 12, 12, 14, 15, 17})) == 4);
    CHECK(openingKinds(cards({1, 1, 1, 10, 10, 19, 19, 2, 3, 5, 6, 7, 8})) == 1);
    CHECK(openingKinds(cards({1, 1, 1, 10, 10, 19, 20, 2, 3, 5, 6, 7, 8})) == 0);
}
void opening() {
    Deal d;
    d.hand(0, small);
    d.set(55, 13);
    d.set(54, 18);
    d.set(53, 22);
    auto g = d.game();
    auto a = g.view(0), b = g.view(1);
    CHECK(a.left[0] == 55 && b.tile == -1);
    CHECK(std::accumulate(a.hand.begin(), a.hand.end(), 0) == 14);
    CHECK(std::accumulate(b.hand.begin(), b.hand.end(), 0) == 13);
    CHECK(has(g, 0, "SHOW"));
    auto noShow = g;
    noShow.advance(pass);
    move(noShow, 0, "HU");
    check(noShow, {27, -9, -9, -9});
    CHECK(!noShow.transfers()[0].big && sampled::utility(noShow, 0)[2] == 0);
    move(g, 0, "SHOW");
    CHECK(g.scores()[0] == 9 && g.view(0).left[0] == 55);
    CHECK(g.view(1).visible[13] == 2);
    move(g, 0, "HU");
    check(g, {54, -18, -18, -18});
    CHECK(sampled::utility(g, 0)[0] == 9);
    auto other = d.game(2);
    other.advance(pass);
    move(other, 2, "HU");
    check(other, {-9, -9, 27, -9});
    CHECK(other.nextDealer() == 2);
}
void multiple() {
    Deal d;
    d.hand(1, small);
    d.hand(2, small);
    d.set(55, 13);
    d.set(54, 19);
    d.set(53, 21);
    auto g = d.game();
    g.advance(pass);
    move(g, 0, "PLAY B5");
    CHECK(g.view(1).fan.total == 6 && g.view(2).fan.total == 6);
    g.advance({"PASS", "HU", "HU", "PASS"});
    check(g, {-21, 14, 7, 0});
    CHECK(g.nextDealer() == 1 || g.nextDealer() == 2);
    CHECK(sampled::utility(g, 0)[4] == 14);
}
void pairDraw() {
    // Dealer is waiting on T3/T6 after declaring W1. Pick a fixed wall where
    // the rolled stack contains both winning tiles, without touching judge state.
    bool tested = false, missed = false;
    for (int k = 0; k < 6; ++k) {
        Deal d;
        d.hand(0, {0, 0, 0, 0, 1, 2, 3, 9, 10, 11, 13, 13, 21});
        d.set(55, 22);
        d.set(2 * k, 20);
        d.set(2 * k + 1, 23);
        d.set(54, 19);
        d.set(53, 20);
        auto g = d.game();
        g.advance(pass);
        CHECK(has(g, 0, "BU W1") && has(g, 0, "OPEN W1"));
        auto free = g;
        move(free, 0, "BU W1");
        CHECK(free.view(0).tile == d.w[0] && free.view(0).left[0] == 54 && has(free, 0, "PLAY W2"));
        move(g, 0, "OPEN W1");
        CHECK(g.view(0).phase == "BLOOM" && g.view(0).left[0] == 53);
        if (g.view(0).fan.total == 12) {
            CHECK(g.view(0).secondTile == 23);
            move(g, 0, "HU");
            check(g, {65, -26, -26, -13});
            tested = true;
        } else if (!has(g, 0, "HU")) {
            g.advance(pass);
            CHECK(g.view(1).phase == "CANNON");
            g.advance(pass);
            CHECK(g.view(1).phase == "DRAW" && g.view(0).lockedSeats[0]);
            missed = true;
        }
    }
    CHECK(tested && missed);
}
void rob() {
    Deal d;
    d.hand(2, {0, 0, 0, 1, 2, 3, 9, 10, 11, 13, 13, 21, 22});
    d.hand(3, {1, 2, 3, 4, 5, 9, 10, 11, 18, 19, 20, 22, 22});
    d.set(55, 26);
    d.set(54, 0);
    d.set(53, 9);
    d.set(52, 10);
    auto g = d.game();
    g.advance(pass);
    move(g, 0, "PLAY T9");
    g.advance(pass);
    move(g, 1, "PLAY W1");
    CHECK(has(g, 2, "OPEN W1") && has(g, 3, "HU") && g.view(3).fan.total == 1);
    auto bu = g;
    move(bu, 2, "BU W1");
    CHECK(bu.view(2).phase == "DRAW");
    move(g, 2, "OPEN W1");
    CHECK(g.view(3).phase == "ROB" && g.view(3).fan.total == 6 && has(g, 3, "HU"));
    CHECK(g.view(1).passedValue[3] == 0 && g.view(3).passedValue[3] == 1);
    move(g, 3, "HU");
    check(g, {0, 0, -6, 6});
    CHECK(g.transfers().front().reason == "ROB");
}
void passWin() {
    Deal d;
    d.hand(3, small);
    d.set(55, 26);
    d.set(54, 13);
    d.set(53, 13);
    d.set(52, 13);
    auto g = d.game();
    g.advance(pass);
    move(g, 0, "PLAY T9");
    g.advance(pass);
    move(g, 1, "PLAY B5");
    CHECK(has(g, 3, "HU"));
    g.advance(pass);
    move(g, 2, "PLAY B5");
    CHECK(!has(g, 3, "HU"));
    g.advance(pass);
    CHECK(has(g, 3, "HU"));
}
void sea() {
    Deal d;
    d.hand(0, small);
    d.set(0, 13);
    auto g = d.game();
    g.advance(pass);
    for (int i = 0; i < 55; ++i) {
        int s = i % 4;
        move(g, s, "PLAY " + code(g.view(s).tile));
        g.advance(pass);
    }
    CHECK(g.view(2).phase == "SEA" && g.view(2).tile == -1);
    auto none = g;
    for (int i = 0; i < 4; ++i)
        none.advance(pass);
    check(none, {0, 0, 0, 0});
    CHECK(g.view(3).phase == "SEA");
    CHECK(has(g, 3, "TAKE"));
    auto self = g;
    self.advance(pass);
    move(self, 0, "TAKE");
    CHECK(self.view(0).left[0] == 0 && self.view(0).fan.total == 6);
    move(self, 0, "HU");
    check(self, {42, -14, -14, -14});
    move(g, 3, "TAKE");
    CHECK(has(g, 3, "PLAY B5") && !has(g, 3, "PLAY W1"));
    move(g, 3, "PLAY B5");
    move(g, 0, "HU");
    check(g, {14, 0, 0, -14});
}
} // namespace
int main() {
    hands();
    opening();
    multiple();
    pairDraw();
    rob();
    passWin();
    sea();
    std::cout << "cs-v2 checks passed\n";
}
