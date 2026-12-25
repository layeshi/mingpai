// Partition the first deal-in and all payments by the last decision made.
// No labels influence a player's move or the game.
#include "b15.hpp"
#include "b14.hpp"
#include "practice.hpp"
#include "regional.hpp"
#include <algorithm>
#include <iostream>
using namespace mingju;
using namespace mingju::regional;
int main(int argc, char **argv) {
    if (argc != 5)
        return 2;
    bool sc = string(argv[1]) == "sc", base = string(argv[4]) == "B14";
    Balance w{};
    if (!base)
        for (int &a : w)
            if (!(std::cin >> a))
                return 2;
    int first = std::stoi(argv[2]), n = std::stoi(argv[3]);
    for (int seed = first; seed < first + n; seed++) {
        int seat = seed % 4;
        regional::Table g(sc, shuffleWall(108, seed));
        int previous = -1, firstLoss = -1, paid = 0, high = 0, win = 0, declined = 0, peng = 0, chi = 0,
            gang = 0, drawn = 0;
        int pointsReceived = 0, pointsLost = 0, earned = 0, spent = 0, check = 0, flush = 0, triple = 0,
            pair = 0;
        while (!g.done()) {
            Replies a;
            auto v = g.view(seat);
            for (int s = 0; s < 4; s++) {
                auto obs = g.view(s);
                a[s] = s == seat ? (base ? b14(obs) : balanceAction(obs, w)).action
                                 : choose(obs, obs.lack[s]).action;
            }
            if (a[seat] != "HU" && std::find(v.legal.begin(), v.legal.end(), "HU") != v.legal.end())
                declined++;
            if (a[seat].find("PLAY ") == 0) {
                int t = parse(a[seat].substr(5));
                previous = t / 9 == v.lack[seat]  ? (v.legal.size() == 1 ? 0 : 1)
                           : v.phase == "DISCARD" ? 2
                           : v.legal.size() == 1  ? 3
                                                  : 4;
            } else if (a[seat].find("GANG ") == 0 || a[seat].find("BU ") == 0)
                previous = 5;
            size_t idx = g.transfers().size();
            g.advance(a);
            for (; idx < g.transfers().size(); idx++) {
                auto &p = g.transfers()[idx];
                if (p.reason == "GANG") {
                    if (p.from == seat)
                        spent += p.amount;
                    if (p.to == seat)
                        earned += p.amount;
                }
                if (p.reason == "CHECK")
                    check += ((p.to == seat) - (p.from == seat)) * p.amount;
                if (p.reason != "HU" && p.reason != "SELF" && p.reason != "ROB")
                    continue;
                if (p.to == seat) {
                    win = 1;
                    high = p.amount >= (sc ? 2 : 6);
                    drawn = p.reason == "SELF";
                    pointsReceived += p.amount;
                    auto h = v.hand;
                    if (!drawn)
                        ++h[v.tile];
                    int mask = 0, even = 1, all = 1;
                    for (int i = 0; i < 27; i++)
                        if (h[i]) {
                            mask |= 1 << (i / 9);
                            if (h[i] % 2)
                                even = 0;
                            if (h[i] == 1 || h[i] == 4)
                                all = 0;
                        }
                    for (auto pack : v.packs) {
                        mask |= 1 << (pack.tile / 9);
                        if (pack.type == 1)
                            all = 0;
                    }
                    flush = (mask & (mask - 1)) == 0;
                    pair = even && v.packs.empty();
                    triple = all && !pair;
                }
                if (p.from == seat) {
                    if (p.reason == "SELF")
                        pointsLost += p.amount;
                    else {
                        paid += p.amount;
                        if (firstLoss < 0)
                            firstLoss = previous;
                    }
                }
            }
        }
        for (auto &e : g.events()) {
            if (e.find(std::to_string(seat) + " PENG") == 0)
                peng++;
            if (e.find(std::to_string(seat) + " CHI") == 0)
                chi++;
            if (e.find(std::to_string(seat) + " GANG") == 0)
                gang++;
        }
        std::cout << seed << ' ' << g.scores()[seat] << ' ' << win << ' ' << high << ' ' << firstLoss
                  << ' ' << paid << ' ' << declined << ' ' << peng << ' ' << chi << ' ' << gang << ' '
                  << drawn << ' ' << pointsReceived << ' ' << pointsLost << ' ' << earned << ' '
                  << spent << ' ' << check << ' ' << flush << ' ' << triple << ' ' << pair << '\n';
    }
}
