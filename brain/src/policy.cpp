#include "mcr.hpp"
#include "shanten.h"
#include <algorithm>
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
} // namespace mingju::mcr
