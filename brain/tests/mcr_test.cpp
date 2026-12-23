#include "network.hpp"
#include "attack.hpp"
#include <algorithm>
#include <iostream>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
using namespace mingju::mcr;
using namespace std;
#define CHECK(test)                                                                                    \
    do {                                                                                               \
        if (!(test)) throw runtime_error(#test);                                                       \
    } while (false)
static void same(const View &a, const View &b) {
    CHECK(features(a)==features(b));
    CHECK(a.discarded == b.discarded && a.exposed == b.exposed);
    auto left = mingju::attack(a, true, -1, true), right = mingju::attack(b, true, -1, true);
    CHECK(left.action == right.action && left.reason == right.reason);
    CHECK(a.request == b.request && a.hand == b.hand && a.visible == b.visible && a.legal == b.legal &&
          a.left == b.left && a.fan.total == b.fan.total && a.fan.details == b.fan.details &&
          a.actor == b.actor && a.tile == b.tile && a.wind == b.wind && a.seat == b.seat &&
          a.phase == b.phase && a.packs.size() == b.packs.size());
    for (size_t i = 0; i < a.packs.size(); i++) {
        auto x = a.packs[i], y = b.packs[i];
        CHECK(x.type == y.type && x.tile == y.tile && x.offer == y.offer);
    }
    for (int k = 0; k < 3; k++) {
        auto x = decide(a, k, 123), y = decide(b, k, 123);
        CHECK(x.action == y.action && x.reason == y.reason);
    }
}
static void reject(Table &t, Replies a) {
    auto before = t;
    bool caught = false;
    try {
        t.advance(a);
    } catch (const invalid_argument &) {
        caught = true;
    }
    CHECK(caught);
    for (int i = 0; i < 4; i++)
        same(t.view(i), before.view(i));
}
static void score() {
    Counts h{};
    for (int t : {0, 1, 2, 3, 4, 5, 13, 13, 15, 16, 17, 21, 22})
        ++h[t];
    auto f = [&](int t, bool self, bool fourth = false, bool kong = false, bool last = false) {
        return evaluate(h, {}, t, 0, 0, self, fourth, kong, last);
    };
    CHECK(f(20, false).total == 5 && f(20, true).total == 7);
    CHECK(f(23, false).total == 13 && f(23, true).total == 15);
    CHECK(f(20, true, true).total == 11);
    CHECK(f(20, false, false, true).details.find("抢杠和") != string::npos);
    auto withKong = h;
    withKong[0] = withKong[1] = withKong[2] = 0;
    CHECK(
        evaluate(withKong, {{3, 0, 0}}, 20, 0, 0, true, false, true, false).details.find("杠上开花") !=
        string::npos);
    CHECK(f(20, false, false, false, true).details.find("海底捞月") != string::npos);
    Counts orphans{};
    for (int t : {0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33})
        ++orphans[t];
    CHECK(evaluate(orphans, {}, 33, 1, 0, false, false, false, false).total >= 88);
}
// Place only required tiles, then fill all other slots from the remaining deck.
static Table fixture(array<string, 4> hands, string draw) {
    vector<int> wall(136, -1);
    Counts left;
    left.fill(4);
    auto put = [&](int pos, string t) {
        wall[pos] = parse(t);
        CHECK(--left[wall[pos]] >= 0);
    };
    put(20, draw);
    for (int i = 0; i < 4; i++) {
        istringstream in(hands[i]);
        int j = 33;
        for (string t; in >> t;) {
            CHECK(j >= 21);
            put(34 * i + j--, t);
        }
    }
    int t = 0;
    for (int &x : wall)
        if (x == -1) {
            while (!left[t])
                ++t;
            x = t;
            --left[t];
        }
    Table table(wall, 0);
    Replies pass{"PASS", "PASS", "PASS", "PASS"};
    table.advance(pass);
    table.advance(pass);
    return table;
}
static bool can(const View &v, string a) {
    return find(v.legal.begin(), v.legal.end(), a) != v.legal.end();
}
static void conflicts() {
    const string wait = "W1 W2 W3 W4 W5 W6 B5 B5 B7 B8 B9 T4 T5";
    auto low = fixture({wait, "", "", ""}, "T3");
    CHECK(low.view(0).fan.total == 7 && !can(low.view(0), "HU"));
    reject(low, {"HU", "PASS", "PASS", "PASS"});
    auto multi = fixture({"", wait, wait, "T6 T6 W1"}, "T6");
    multi.advance({"PLAY T6", "PASS", "PASS", "PASS"});
    CHECK(can(multi.view(1), "HU") && can(multi.view(2), "HU"));
    CHECK(!can(multi.view(2), "CHI T5 W1"));
    multi.advance({"PASS", "HU", "HU", "PENG W1"});
    CHECK(multi.result().winner == 1 && multi.result().payer == 0);
    auto call = fixture({"", "T1 T2 T4 T5 W9", "T3 T3 B5", ""}, "T3");
    call.advance({"PLAY T3", "PASS", "PASS", "PASS"});
    for (auto a : {"CHI T2 W9", "CHI T3 W9", "CHI T4 W9"})
        CHECK(can(call.view(1), a));
    call.advance({"PASS", "CHI T2 W9", "PENG B5", "PASS"});
    CHECK(call.actor() == 2 && call.phase() == "PENG" && call.tile() == parse("B5"));
    auto concealed = fixture({"J1 J1 J1", "", "", ""}, "J1");
    concealed.advance({"GANG J1", "PASS", "PASS", "PASS"});
    CHECK(concealed.view(0).tile == parse("J1"));
    CHECK(concealed.view(1).tile == -1 && concealed.view(1).visible[parse("J1")] == 0);
    concealed.advance({"PASS", "PASS", "PASS", "PASS"});
    CHECK(concealed.actor() == 0 && concealed.phase() == "DRAW" && concealed.remaining()[0] == 19);
}
int main() {
    score();
    conflicts();
    vector<int> wall;
    for (int t = 0; t < 34; t++) {
        CHECK(parse(code(t)) == t);
        for (int i = 0; i < 4; i++)
            wall.push_back(t);
    }
    CHECK(local(parse("T4")) == "b4" && local(parse("B5")) == "p5");
    mt19937 rng(42);
    Replies pass{"PASS", "PASS", "PASS", "PASS"};
    int probes = 0;
    set<string> actions;
    int ended = 0, wins = 0, drawn = 0;
    for (int round = 0; round < 40; round++) {
        shuffle(wall.begin(), wall.end(), rng);
        Table t(wall, round % 4);
        t.advance(pass);
        t.advance(pass);
        reject(t, pass);
        reject(t, {"PLAY J8", "PASS", "PASS", "PASS"});
        reject(t, {t.view(0).legal.back(), "HU", "PASS", "PASS"});
        for (int s = 0; s < 4; s++)
            for (int variant = 0; variant < 2; variant++) {
                auto alt = wall;
                vector<int> positions;
                for (int j = 0; j < 136; j++) {
                    bool dealt = j % 34 >= 21;
                    if (variant ? (!dealt && j != 20) : (dealt && j / 34 != s)) positions.push_back(j);
                }
                for (int i = int(positions.size()) - 1; i > 0; i--)
                    swap(alt[positions[i]], alt[positions[rng() % (i + 1)]]);
                CHECK(alt != wall);
                Table other(alt, round % 4);
                other.advance(pass);
                other.advance(pass);
                same(t.view(s), other.view(s));
                if (s != 0 && variant == 0) {
                    // Advance both judges to the same discard, then test the claim decision.
                    auto left = t;
                    Replies actions{code(t.tile()), "PASS", "PASS", "PASS"};
                    actions[0] = "PLAY " + actions[0];
                    left.advance(actions);
                    other.advance(actions);
                    same(left.view(s), other.view(s));
                }
                probes++;
            }
        int step = 0;
        while (!t.done()) {
            CHECK(++step < 300);
            Replies a;
            for (int s = 0; s < 4; s++) {
                auto v = t.view(s);
                if (v.phase == "DRAW" && v.actor != s) CHECK(v.tile == -1);
                for (auto &action : v.legal) {
                    string op = action.substr(0, action.find(' '));
                    if (op == "CHI") CHECK(s == (v.actor + 1) % 4);
                    if (op == "HU") CHECK(v.fan.total >= 8);
                    if ((op == "CHI" || op == "PENG" || op == "GANG" || op == "BUGANG"))
                        CHECK(v.left[(v.actor + 1) % 4]);
                    if (op == "GANG" || op == "BUGANG") CHECK(v.left[s]);
                }
                a[s] = decide(v, (s + round) % 3, rng()).action;
                actions.insert(a[s].substr(0, a[s].find(' ')));
            }
            t.advance(a);
        }
        auto r = t.result();
        CHECK(accumulate(r.scores.begin(), r.scores.end(), 0) == 0);
        CHECK(t.result().scores == r.scores);
        ended++;
        if (r.winner >= 0) {
            wins++;
            CHECK(r.fan.total >= 8);
        } else {
            drawn++;
            CHECK(r.scores == Seats{});
        }
    }
    CHECK(wins && drawn && actions.count("CHI") && actions.count("PENG"));
    cout << "isolation=" << probes << " policies=3 games=" << ended << " wins=" << wins
         << " draws=" << drawn << endl;
}
