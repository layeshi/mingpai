// One policy on all four seats in turn. Pair by wall and seat in train_regional.py.
#include "attack.hpp"
#include "b12.hpp"
#include "b13.hpp"
#include "b14.hpp"
#include "learnt.hpp"
#include "practice.hpp"
#include "regional.hpp"
#include <algorithm>
#include <iostream>
#include <numeric>
#include <stdexcept>

using namespace mingju;
using namespace mingju::mcr;
namespace {
void check(bool ok, const char *why) {
    if (!ok)
        throw std::runtime_error(why);
}
void play(bool sc, int seed, int seat, const string &mode, bool mixed, const regional::Weights &w,
          const regional::Style &style) {
    regional::Table table(sc, shuffleWall(108, seed));
    long long peak = 0, otherPeak = 0;
    int multi = 0;
    for (int step = 0; !table.done(); ++step) {
        check(step < 350, "unfinished");
        Replies actions;
        for (int s = 0; s < 4; ++s) {
            auto v = table.view(s);
            auto start = Clock::now();
            if (s != seat) {
                if (mixed && s == (seat + 1) % 4)
                    actions[s] = attack(v, false, v.lack[s], true).action;
                else
                    actions[s] = regional::choose(v, v.lack[s]).action;
            } else {
                bool opening = v.phase == "LACK" || v.phase == "SWAP";
                if (mode == "B11" || (mode == "opening" && !opening) || (mode == "later" && opening))
                    actions[s] = attack(v, false, v.lack[s], true).action;
                else if (mode == "B12")
                    actions[s] = regional::b12(v).action;
                else if (mode == "B14")
                    actions[s] = regional::b14(v).action;
                else if (mode == "B13")
                    actions[s] = regional::b13(v).action;
                else if (mode == "route")
                    actions[s] = regional::routeAction(v,style).action;
                else if (mode == "value")
                    actions[s] = regional::valueAction(v, style).action;
                else
                    actions[s] = regional::rankAction(v, w).action;
            }
            long long us =
                std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - start).count();
            auto &maxTime = s == seat ? peak : otherPeak;
            maxTime = std::max(maxTime, us);
            check(us < 500000, "decision timeout");
        }
        if (sc && std::count(actions.begin(), actions.end(), "HU") > 1)
            multi = 1;
        table.advance(actions); // validates every reply
    }
    int win = 0, loss = 0, cost = 0, high = 0, kong = 0, checkScore = 0, show = 0, birds = 0;
    Seats ledger{};
    for (auto &p : table.transfers()) {
        ledger[p.from] -= p.amount;
        ledger[p.to] += p.amount;
        int change = ((p.to == seat) - (p.from == seat)) * p.amount;
        if (p.reason == "HU" || p.reason == "SELF" || p.reason == "ROB") {
            if (p.to == seat) {
                win = 1;
                if (p.amount >= (sc ? 2 : 6))
                    high = 1;
            }
            if (p.from == seat && p.reason != "SELF") {
                loss = 1;
                cost += p.amount;
            }
        } else if (p.reason == "GANG")
            kong += change;
        else if (p.reason == "CHECK")
            checkScore += change;
        else if (p.reason == "SHOW")
            show += change;
        else
            throw std::logic_error("unknown transfer");
    }
    for (const auto &event : table.events()) {
        if (event.find("BIRD ") != 0)
            continue;
        int winner = table.transfers().back().to;
        int hits = (parse(event.substr(5, 2)) % 9 % 4 == winner) +
                   (parse(event.substr(8, 2)) % 9 % 4 == winner);
        birds = (ledger[seat] - show) / (1 + hits) * hits;
    }
    check(ledger == table.scores() && std::accumulate(ledger.begin(), ledger.end(), 0) == 0, "scores");
    std::cout << seed << '\t' << seat << '\t' << ledger[seat] << '\t' << win << '\t' << loss << '\t'
              << cost << '\t' << high << '\t' << kong << '\t' << checkScore << '\t' << show << '\t'
              << birds << '\t' << multi << '\t' << peak << '\t' << otherPeak << '\n';
}
} // namespace
int main(int argc, char **argv) {
    if (argc != 6)
        return 2;
    string rule = argv[1], mode = argv[4], lineup = argv[5];
    bool sc = rule == "sc";
    int first = std::stoi(argv[2]), count = std::stoi(argv[3]);
    if ((!sc && rule != "cs") || (lineup != "base" && lineup != "mixed") ||
        !(mode == "B14" || mode == "B13" || mode == "B12" || mode == "value" ||
          mode == "route" || mode == "B11" || mode == "train" ||
          (sc && (mode == "opening" || mode == "later"))) ||
        first < 0 || first > 100000000 || count <= 0 || count > 50000)
        return 2;
    regional::Weights w{};
    regional::Style style{};
    if (mode == "value" || mode == "route") {
        for (auto &item : style)
            if (!(std::cin >> item) || item < -1000 || item > 1000)
                return 2;
        string extra;
        if (std::cin >> extra)
            return 2;
    } else if (mode != "B11" && mode != "B12" && mode != "B13" && mode != "B14") {
        for (int *p :
             {&w.flush, &w.pairs, &w.pungs, &w.outs, &w.risk, &w.claim, &w.keepPair, &w.keepTriplet,
              &w.shortSuit, &w.openingPair, &w.openingTriplet, &w.openingLink, &w.gift})
            if (!(std::cin >> *p) || *p < -1000 || *p > 1000)
                return 2;
        string extra;
        if (std::cin >> extra)
            return 2;
    }
    for (int seed = first; seed < first + count; ++seed)
        for (int s = 0; s < 4; ++s) {
            try {
                play(sc, seed, s, mode, lineup == "mixed", w, style);
            } catch (const std::exception &e) {
                std::cerr << seed << ' ' << s << ' ' << e.what() << '\n';
                return 1;
            }
        }
}
