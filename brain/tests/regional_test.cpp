#include "practice.hpp"
#include "regional.hpp"
#include <algorithm>
#include <iostream>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
using namespace mingju;
using namespace mingju::mcr;
using namespace std;
#define CHECK(x)                                                                                        \
    if (!(x)) throw runtime_error(#x)
static void fixtures() {
    Counts h{};
    for (int t : {0, 1, 2, 3, 4, 5, 10, 11, 12, 15, 16, 17, 14, 14})
        ++h[t];
    CHECK(!regional::points(h, {}, -1) && regional::points(h, {}, 2) == 1 &&
          !regional::points(h, {}, 1));
    h[14] = 0;
    h[13] = 2;
    CHECK(regional::points(h, {}, -1) == 1);
    h = {};
    for (int i = 0; i < 7; i++)
        h[i] = 2;
    CHECK(regional::points(h, {}, -1) == 6 && regional::points(h, {}, 2) == 8);
    // Give East four identical starting tiles. The remaining ten include a
    // valid 258 eye and a two-sided wait. Both replacement modes must exist.
    vector<int> wall = shuffleWall(108, 27);
    int pos = 107;
    for (int t : {0, 0, 0, 0, 1, 2, 3, 9, 10, 11, 13, 13, 21, 22}) {
        int target = pos == 94 ? 55 : pos;
        int j = 0;
        while (j <= pos && wall[j] != t)
            j++;
        CHECK(j <= pos);
        swap(wall[j], wall[target]);
        pos--;
    }
    regional::Table cs(false, wall, regional::Changsha::Legacy);
    Replies a{"SHOW", "PASS", "PASS", "PASS"};
    cs.advance(a);
    auto v = cs.view(0);
    CHECK(cs.scores()[0] == 3);
    CHECK(cs.view(1).visible[0] == 4);
    CHECK(count(v.legal.begin(), v.legal.end(), "OPEN W1"));
    CHECK(count(v.legal.begin(), v.legal.end(), "BU W1"));
    auto free = cs;
    a[0] = "BU W1";
    free.advance(a);
    CHECK(free.view(0).legal.size() > 1);
    a[0] = "OPEN W1";
    cs.advance(a);
    CHECK(cs.view(1).visible[0] == 4);
    v = cs.view(0);
    for (auto &move : v.legal) {
        CHECK(move == "HU" || move == "PLAY " + code(v.tile));
    }
}
int main() {
    fixtures();
    for (auto rule : {"mcr-v1", "cs-v1", "cs-v2", "sc-v1"}) {
        string req = string(rule) + " 183 1\n";
        for (int i = 0;; i++) {
            CHECK(i < 90);
            string result = practice(req);
            CHECK(result == practice(req));
            if (result.find("END|") == 0) break;
            stringstream in(result);
            string field;
            for (int j = 0; j < 4; j++)
                getline(in, field, '|');
            CHECK(!field.empty());
            req += field + "\n";
        }
    }
    for (bool sc : {false, true}) {
        set<string> ops;
        int wins = 0, checks = 0, multi = 0, regressions = 0;
        for (int seed = 1; seed <= 80; seed++) {
            auto wall = shuffleWall(108, seed);
            int base = 0;
            for (bool shared : {false, true}) {
                regional::Table table(sc, wall);
                int swapSuit = -1, lack = -1, clearAt = -1, turns = 0;
                auto start = Clock::now();
                for (int i = 0; !table.done(); i++) {
                    CHECK(i < 250);
                    Replies a;
                    for (int s = 0; s < 4; s++) {
                        auto v = table.view(s);
                        if (table.retired(s)) {
                            CHECK(v.legal == vector<string>{"PASS"});
                            CHECK(v.actor != s);
                        }
                        if (v.phase == "DRAW" && s != v.actor) {
                            CHECK(v.tile == -1);
                        }
                        for (int t = 0; t < 27; t++) {
                            CHECK(v.visible[t] + v.hand[t] <= 4);
                        }
                        for (auto &x : v.legal)
                            if (sc) {
                                CHECK(x.find("CHI") != 0);
                            }
                        a[s] = regional::choose(v, table.lack(s), shared && s == 0).action;
                        ops.insert(a[s].substr(0, a[s].find(' ')));
                    }
                    if (a[0].find("SWAP ") == 0) swapSuit = parse(a[0].substr(5, 2)) / 9;
                    if (a[0].find("LACK ") == 0) lack = string("WBT").find(a[0][5]);
                    if (a[0].find("PLAY ") == 0) {
                        turns++;
                        if (sc && clearAt < 0 && parse(a[0].substr(5)) / 9 != lack) clearAt = turns;
                    }
                    int claims = count(a.begin(), a.end(), "HU");
                    if (claims > 1) {
                        multi++;
                        cerr << "multi " << sc << " " << seed << " " << shared << " " << i << " "
                             << claims << "\n";
                    }
                    table.advance(a);
                    if (claims > 1 && sc)
                        for (int s = 0; s < 4; s++)
                            if (a[s] == "HU") {
                                CHECK(table.retired(s));
                            }
                    CHECK(accumulate(table.scores().begin(), table.scores().end(), 0) == 0);
                }
                Seats ledger{};
                int checkLoss = 0;
                for (auto &x : table.transfers()) {
                    CHECK(x.amount > 0 && x.from != x.to);
                    ledger[x.from] -= x.amount;
                    ledger[x.to] += x.amount;
                    if (x.reason == "CHECK") {
                        checks++;
                        if (x.from == 0) checkLoss += x.amount;
                    }
                    wins += x.reason == "SELF" || x.reason == "HU";
                }
                CHECK(ledger == table.scores());
                if (shared)
                    regressions += ledger[0] < base;
                else
                    base = ledger[0];
                cout << (sc ? "sc" : "cs") << " " << seed << " " << shared << " " << ledger[0] << " "
                     << checkLoss << " "
                     << chrono::duration_cast<chrono::microseconds>(Clock::now() - start).count() << " "
                     << swapSuit << " " << lack << " " << clearAt << "\n";
            }
        }
        CHECK(wins && ops.count("PENG"));
        if (sc) {
            CHECK(checks && multi && ops.count("SWAP") && ops.count("LACK"));
        } else {
            CHECK(ops.count("BU") && ops.count("SHOW"));
        }
        cerr << (sc ? "sc" : "cs") << " multi=" << multi << " checks=" << checks
             << " regressions=" << regressions << "\n";
    }
}
