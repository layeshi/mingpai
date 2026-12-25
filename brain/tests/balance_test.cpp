// Check exactly which exchange and discards the player can use. A seat
// never receives the contents of either of the other two exchanges.
#include "../src/b15_history.hpp"
#include "practice.hpp"
#include "regional.hpp"
#include <algorithm>
#include <stdexcept>
using namespace mingju;
using namespace mingju::mcr;
namespace {
void require(bool b) {
    if (!b)
        throw std::logic_error("player history mismatch");
}
void check(bool sc, int seed) {
    auto wall = shuffleWall(108, seed);
    regional::Table table(sc, wall);
    array<Exchange, 4> expected{};
    vector<int> river;
    while (!table.done()) {
        Replies a;
        for (int s = 0; s < 4; s++) {
            auto v = table.view(s);
            int paid = 0;
            for (const auto &t : table.transfers())
                if (t.from == s && (t.reason == "HU" || t.reason == "ROB"))
                    paid += t.amount;
            require(v.previousLiability == paid);
            require(v.exchanged.sent == expected[s].sent);
            require(v.exchanged.received == expected[s].received);
            require(v.river.size == int(river.size()));
            require(std::equal(river.begin(), river.end(), v.river.tile.begin()));
            a[s] = regional::choose(v, v.lack[s]).action;
        }
        for (int s = 0; s < 4; s++) {
            if (a[s].find("SWAP ") == 0) {
                for (int pos : {5, 8, 11}) {
                    int t = parse(a[s].substr(pos, 2));
                    ++expected[s].sent[t];
                    ++expected[(s + 1) % 4].received[t];
                }
            }
            if (a[s].find("PLAY ") == 0)
                river.push_back(27 * s + parse(a[s].substr(5)));
        }
        table.advance(a);
    }
    require(!river.empty());
    for (int s = 0; s < 4; s++)
        require(table.snapshot(s).river.size == int(river.size()));
}
void hidden() {
    auto wall = shuffleWall(108, 3100);
    regional::Table a(true, wall);
    std::reverse(wall.begin(), wall.begin() + 56);
    std::swap(wall[65], wall[67]);
    regional::Table b(true, wall);
    Replies x, y;
    for (int s = 0; s < 4; s++)
        x[s] = y[s] = a.view(s).legal.front();
    y[2] = b.view(2).legal.back();
    require(y[2] != x[2]);
    a.advance(x);
    b.advance(y);
    auto v = a.view(0), w = b.view(0);
    require(v.hand == w.hand && v.exchanged.sent == w.exchanged.sent &&
            v.exchanged.received == w.exchanged.received);
    x = y = {"LACK W", "LACK W", "LACK W", "LACK W"};
    a.advance(x);
    b.advance(y);
    // Seat 1 sent to seat 2 and received from seat 0, so seat 2’s
    // private selection and the hidden first draw are not observable.
    for (int t = 0; t < 27; t++) {
        auto left = regional::balance::observations(a.view(1), 2, t);
        auto right = regional::balance::observations(b.view(1), 2, t);
        require(left == right);
    }
}
} // namespace
int main() {
    for (int i = 0; i < 100; i++) {
        check(false, i);
        check(true, i);
    }
    hidden();
}
