// One policy on all four seats in turn. Pair by wall and seat in train_regional.py.
#include "attack.hpp"
#include "b12.hpp"
#include "b13.hpp"
#include "b14.hpp"
#include "b15_sichuan.hpp"
#include "b15.hpp"
#include "cs_v2/policy.hpp"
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
void report(const regional::Table &table, int seed, int seat, int multi, long long peak,
            long long otherPeak) {
    int win = 0, loss = 0, cost = 0, high = 0, kong = 0, checkScore = 0, show = 0, birds = 0;
    Seats ledger{};
    for (auto &p : table.transfers()) {
        ledger[p.from] -= p.amount;
        ledger[p.to] += p.amount;
        birds += p.birdBonus * ((p.to == seat) - (p.from == seat));
        int change = ((p.to == seat) - (p.from == seat)) * p.amount;
        if (p.reason == "HU" || p.reason == "SELF" || p.reason == "ROB") {
            if (p.to == seat) {
                win = 1;
                if (p.big)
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
            show += p.beforeBirds() * ((p.to == seat) - (p.from == seat));
        else
            throw std::logic_error("unknown transfer");
    }
    check(ledger == table.scores() && std::accumulate(ledger.begin(), ledger.end(), 0) == 0, "scores");
    std::cout << seed << '\t' << seat << '\t' << ledger[seat] << '\t' << win << '\t' << loss << '\t'
              << cost << '\t' << high << '\t' << kong << '\t' << checkScore << '\t' << show << '\t'
              << birds << '\t' << multi << '\t' << peak << '\t' << otherPeak << '\n';
}
void play(bool sc, regional::Changsha version, int seed, int seat, const string &mode, int mixed, const regional::Weights &w,
          const regional::Style &style, const regional::Balance &balance) {
    regional::Table table(sc, shuffleWall(108, seed), version);
    long long peak = 0, otherPeak = 0;
    int multi = 0;
    for (int step = 0; !table.done(); ++step) {
        check(step < 350, "unfinished");
        Replies actions;
        for (int s = 0; s < 4; ++s) {
            auto v = table.view(s);
            auto start = Clock::now();
            if (s != seat) {
                if (mixed == 2 && s == (seat + 1) % 4)
                    actions[s] = regional::b13(v).action;
                else if (mixed && s == (seat + 1) % 4)
                    actions[s] = attack(v, false, v.lack[s], true).action;
                else
                    actions[s] = regional::choose(v, v.lack[s]).action;
            } else {
                bool opening = v.phase == "LACK" || v.phase == "SWAP";
                if (mode == "B11" || (mode == "opening" && !opening) || (mode == "later" && opening))
                    actions[s] = attack(v, false, v.lack[s], true).action;
                else if (mode == "B12")
                    actions[s] = regional::b12(v).action;
                else if (mode == "CS2")
                    actions[s] = regional::gold::play(v).action;
                else if (mode == "balance" && regional::gold::trial(balance))
                    actions[s] = regional::gold::moves(v, {balance}).front();
                else if (mode == "balance")
                    actions[s] = regional::balanceAction(v, balance).action;
                else if (mode == "B15")
                    actions[s] = regional::b15Sichuan(v).action;
                else if (mode == "B14")
                    actions[s] = regional::b14(v).action;
                else if (mode == "B13")
                    actions[s] = regional::b13(v).action;
                else if (mode == "route")
                    actions[s] = regional::routeAction(v, style).action;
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
        if ((sc || table.isGold()) && std::count(actions.begin(), actions.end(), "HU") > 1)
            multi = 1;
        table.advance(actions); // validates every reply
    }
    report(table, seed, seat, multi, peak, otherPeak);
}
// Player choices remain functions of their own snapshots. The experiment
// coordinator can reuse a prefix only while all four replies are identical.
struct Group {
    regional::Table table;
    vector<int> ids;
    int step = 0, multi = 0;
    long long peak = 0, other = 0;
};
void sweep(bool sc, int seed, int seat, const vector<regional::Balance> &weights) {
    vector<int> ids(weights.size());
    std::iota(ids.begin(), ids.end(), 0);
    vector<Group> pending;
    pending.push_back({regional::Table(sc, shuffleWall(108, seed)), ids});
    while (!pending.empty()) {
        auto state = std::move(pending.back());
        pending.pop_back();
        auto &g = state.table;
        while (!g.done()) {
            check(state.step++ < 350, "unfinished");
            Replies a;
            vector<string> moves;
            for (int s = 0; s < 4; s++) {
                auto v = g.view(s);
                auto start = Clock::now();
                if (s == seat) {
                    if (v.legal.size() == 1)
                        moves.assign(state.ids.size(), v.legal.front());
                    else {
                        vector<regional::Balance> selected;
                        for (auto id : state.ids)
                            selected.push_back(weights[id]);
                        moves = regional::gold::trial(selected.front())
                                    ? regional::gold::moves(v, selected)
                                    : regional::balanceMoves(v, selected);
                    }
                } else
                    a[s] = regional::choose(v, v.lack[s]).action;
                long long us =
                    std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - start).count();
                auto &peak = s == seat ? state.peak : state.other;
                peak = std::max(peak, us);
                check(us < 500000, "group timeout");
            }
            check(moves.size() == state.ids.size(), "lost candidate");
            vector<std::pair<string, vector<int>>> groups;
            for (size_t j = 0; j < moves.size(); ++j) {
                auto it = std::find_if(groups.begin(), groups.end(),
                                       [&](auto &item) { return item.first == moves[j]; });
                if (it == groups.end())
                    groups.push_back({moves[j], {state.ids[j]}});
                else
                    it->second.push_back(state.ids[j]);
            }
            for (size_t k = groups.size(); k > 0; --k) {
                auto &op = groups[k - 1];
                a[seat] = op.first;
                auto &target = k == 1 ? state : pending.emplace_back(state);
                target.ids = std::move(op.second);
                if ((sc || g.isGold()) && std::count(a.begin(), a.end(), "HU") > 1)
                    target.multi = 1;
                target.table.advance(a);
            }
        }
        for (int id : state.ids) {
            std::cout << id << '\t';
            report(g, seed, seat, state.multi, state.peak, state.other);
        }
    }
}
} // namespace
int main(int argc, char **argv) {
    if (argc == 5 && string(argv[1]) == "sweep") {
        string rule = argv[2];
        int first = std::stoi(argv[3]), n = std::stoi(argv[4]), size;
        if ((rule != "cs" && rule != "cs-v2" && rule != "sc") || first < 180000000 || n < 1 || n > 50000 ||
            first > 200000000 - n || !(std::cin >> size) || size < 1 || size > 64)
            return 2;
        vector<regional::Balance> weights(size);
        for (auto &w : weights)
            for (auto &i : w)
                if (!(std::cin >> i) || i < -10000 || i > 10000)
                    return 2;
        auto trials = std::count_if(weights.begin(), weights.end(), regional::gold::trial);
        if (trials && (rule == "sc" || trials != size)) return 2;
        string extra;
        if (std::cin >> extra)
            return 2;
        for (int i = first; i < first + n; i++)
            for (int seat = 0; seat < 4; seat++) {
                try {
                    sweep(rule == "sc", i, seat, weights);
                } catch (const std::exception &e) {
                    std::cerr << i << ' ' << seat << ' ' << e.what() << '\n';
                    return 1;
                }
            }
        return 0;
    }
    if (argc != 6)
        return 2;
    string rule = argv[1], mode = argv[4], lineup = argv[5];
    bool sc = rule == "sc";
    int first = std::stoi(argv[2]), count = std::stoi(argv[3]);
    if ((!sc && rule != "cs" && rule != "cs-v1" && rule != "cs-v2") || (lineup != "base" && lineup != "mixed" && lineup != "strong") ||
        !(mode == "balance" || mode == "B14" || mode == "B13" || mode == "B12" || mode == "value" ||
          mode == "route" || mode == "B11" || mode == "train" ||
          (mode == "CS2" && (rule == "cs-v2" || rule == "cs")) ||
          (sc && (mode == "B15" || mode == "opening" || mode == "later"))) ||
        first < 0 || first > 1000000000 || count <= 0 || count > 50000)
        return 2;
    regional::Weights w{};
    regional::Style style{};
    regional::Balance balance{};
    if (mode == "balance") {
        for (auto &item : balance)
            if (!(std::cin >> item) || item < -10000 || item > 10000)
                return 2;
        if (regional::gold::trial(balance) && (sc || rule == "cs-v1")) return 2;
        string extra;
        if (std::cin >> extra)
            return 2;
    } else if (mode == "value" || mode == "route") {
        for (auto &item : style)
            if (!(std::cin >> item) || item < -1000 || item > 1000)
                return 2;
        string extra;
        if (std::cin >> extra)
            return 2;
    } else if (mode == "train") {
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
                play(sc, rule == "cs-v1" ? regional::Changsha::Legacy : regional::Changsha::Gold, seed, s, mode, lineup == "strong" ? 2 : lineup == "mixed", w, style, balance);
            } catch (const std::exception &e) {
                std::cerr << seed << ' ' << s << ' ' << e.what() << '\n';
                return 1;
            }
        }
}
