#include "search.hpp"
#include "shanten.h"
#include <algorithm>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <tuple>

namespace mingju::mcr {
namespace {
using Rank = std::tuple<int, int, int>;
int connections(const Counts &h) {
    int n = 0;
    for (int i = 0; i < 34; i++)
        if (h[i]) {
            if (h[i] > 1) n += 3 * (h[i] - 1);
            if (i < 27 && i % 9 < 8 && h[i + 1]) n += 2;
            if (i < 27 && i % 9 < 7 && h[i + 2]) ++n;
        }
    return n;
}
Rank rank(const View &v, const string &action, int policy) {
    auto h = v.hand;
    std::istringstream in(action);
    string op, x, y;
    in >> op >> x >> y;
    if (op == "PENG") h[v.tile] -= 2;
    if (op == "CHI") {
        ++h[v.tile];
        int middle = parse(x);
        for (int t = middle - 1; t <= middle + 1; t++)
            --h[t];
    }
    if (op == "GANG") {
        if (x.empty())
            h[v.tile] -= 3;
        else
            h[parse(x)] -= 4;
    } else if (op != "PASS")
        --h[parse(y.empty() ? x : y)];
    mahjong::tile_t cards[13]{}, tile[34]{};
    int n = 0;
    for (int i = 0; i < 34; i++) {
        tile[i] = mahjong::make_tile("1324"[i / 9] - '0', i % 9 + 1);
        if (h[i] < 0 || h[i] + n > 13) throw std::logic_error("policy hand");
        for (int j = 0; j < h[i]; j++)
            cards[n++] = tile[i];
    }
    // Fixed baseline B1 values pairs and runs. B2 compares structural
    // shanten, then improving unseen counts. Neither predicts MCR win rate.
    int links = connections(h) + (13 - n) * 2;
    if (policy == 1) return {-links, 0, 0};
    int best = 99;
    mahjong::useful_table_t useful{};
    auto consider = [&](auto distance) {
        mahjong::useful_table_t u{};
        int d = distance(cards, n, &u);
        if (d < best) std::fill(std::begin(useful), std::end(useful), false);
        if (d <= best) {
            best = d;
            for (int i = 0; i < 34; i++)
                useful[tile[i]] |= u[tile[i]];
        }
    };
    consider(mahjong::regular_shanten);
    if (n == 13) {
        consider(mahjong::seven_pairs_shanten);
        consider(mahjong::thirteen_orphans_shanten);
    }
    auto visible = v.visible;
    for (auto p : v.packs)
        if (p.type == 3 && p.offer == 0) visible[p.tile] += 4;
    int live = 0;
    for (int i = 0; i < 34; i++)
        if (useful[tile[i]]) live += 4 - v.hand[i] - visible[i];
    return {best, -live, -links};
}
} // namespace
Decision decide(const View &v, int policy, uint32_t random) {
    if (policy == 3 || policy == 4 || policy == 7)
        return search(v, policy, random, Clock::time_point::max());
    if (policy < 0 || policy > 2 || v.legal.empty()) throw std::invalid_argument("strategy");
    if (v.legal.size() == 1) return {v.legal.front(), "only"};
    if (!policy) return {v.legal[random % v.legal.size()], "random"};
    if (std::find(v.legal.begin(), v.legal.end(), "HU") != v.legal.end())
        return {"HU", "fan=" + std::to_string(v.fan.total)};
    Rank best{999, 0, 0};
    string choice;
    unsigned ties = 0;
    for (auto &a : v.legal) {
        Rank r = rank(v, a, policy);
        if (r < best) {
            best = r;
            choice = a;
            ties = 1;
        } else if (r == best && random % (++ties) == 0)
            choice = a;
    }
    auto [d, neg, links] = best;
    return {choice, policy == 1 ? "links=" + std::to_string(-d)
                                : "shape=" + std::to_string(d) + " live=" + std::to_string(-neg) +
                                      " links=" + std::to_string(-links)};
}
// Development heuristics, calibrated separately from the action preference.
Risk estimate(const View &v, int s, int t, double prior) {
    auto &river = v.discarded.at(s);
    auto &packs = v.exposed.at(s);
    int turn = std::accumulate(river.begin(), river.end(), 0);
    int melds = std::accumulate(packs.begin(), packs.end(), 0) / 3;
    double ready = std::clamp(.01 + .014 * turn + .07 * melds + prior, .01, .9);
    double threat = ready * (.45 + .09 * melds);
    double danger = river.at(t) ? .025 : (t >= 27 ? .05 : .09);
    return {ready, threat, threat * danger * (4 - v.visible[t] - v.hand[t]) / 3., 16. + 2 * melds};
}
Decision search(const View &v, int policy, uint32_t seed, Clock::time_point until,
                const std::atomic<bool> *cancel) {
    auto fast = decide(v, 2, seed);
    if (v.phase != "DRAW" || v.actor != v.seat || fast.action.find("PLAY ") != 0) return fast;
    auto stopped = [&] { return (cancel && cancel->load()) || Clock::now() >= until; };
    vector<std::pair<Rank, string>> choices;
    for (auto &a : v.legal)
        if (a.find("PLAY ") == 0) choices.push_back({rank(v, a, 2), a});
    std::sort(choices.begin(), choices.end());
    vector<int> pool;
    for (int t = 0; t < 34; t++) {
        int left = 4 - v.hand[t] - v.visible[t];
        for (auto p : v.packs)
            if (!p.offer && p.tile == t) left -= 4;
        for (int i = 0; i < left; i++)
            pool.push_back(t);
    }
    std::mt19937 rng(seed);
    if (policy == 7 && !pool.empty()) {
        vector<int> draws;
        for (int j = 0; j < 16; j++)
            draws.push_back(pool[rng() % pool.size()]);
        pool = draws;
    }
    if (pool.empty()) return fast;
    double best = -1e9;
    auto result = fast;
    string trace;
    for (size_t i = 0; i < std::min<size_t>(3, choices.size()); i++) {
        int d = parse(choices[i].second.substr(5));
        View next = v;
        --next.hand[d];
        ++next.visible[d];
        double value = 0;
        Counts done{};
        array<int, 34> scores{};
        for (int t : pool) {
            if (stopped()) {
                result.reason += " interrupted";
                return result;
            }
            if (!done[t]++) {
                ++next.hand[t];
                next.tile = t;
                int score = -10000;
                for (int j = 0; j < 34; j++)
                    if (next.hand[j]) {
                        auto [distance, neg, links] = rank(next, "PLAY " + code(j), 2);
                        score = std::max(score, -100 * distance - neg);
                    }
                --next.hand[t];
                if (evaluate(next.hand, v.packs, t, v.seat, v.wind, true, next.visible[t] == 3, false,
                             false)
                        .total >= 8)
                    score = 180;
                scores[t] = score;
            }
            value += scores[t];
        }
        value /= pool.size();
        double loss = 0;
        for (int s = 0; s < 4; s++)
            if (s != v.seat) {
                auto r = estimate(v, s, d);
                loss += r.dealIn * r.loss;
            }
        if (policy == 4) value -= loss * 12;
        trace += " " + code(d) + "=" + std::to_string(value) + "/riskCost=" + std::to_string(loss);
        if (value > best) {
            best = value;
            result.action = choices[i].second;
        }
        result.reason = "draws=" + std::to_string(pool.size()) + trace;
    }
    return result;
}
} // namespace mingju::mcr
