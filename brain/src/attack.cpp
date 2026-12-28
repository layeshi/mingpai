#include "attack.hpp"
#include "regional.hpp"
#include "shanten.h"
#include <algorithm>
#include <numeric>
#include <sstream>
#include <stdexcept>

namespace mingju {
using namespace mcr;
namespace {
struct Rating {
    int score = -100000;
    int liveSelf = 0, liveClaim = 0;
    int distance = 0, penalty = 0;
};

// Track high-value three-chow patterns. Discount mixed shifted chows (6 fan). Each required
// chow may already be exposed, otherwise count the tiles still needed.
int pattern(const Counts &h, const vector<Pack> &packs, const Counts &pool) {
    int best = 0;
    auto target = [&](int a, int b, int c, int extra = 0) {
        int missing = 0, used = 0;
        for (int mid : {a, b, c}) {
            if (std::any_of(packs.begin(), packs.end(),
                            [&](auto p) { return p.type == 1 && p.tile == mid; })) {
                used++;
                continue;
            }
            for (int i = mid - 1; i <= mid + 1; i++)
                if (!h[i]) {
                    if (!pool[i]) return;
                    ++missing;
                }
        }
        if (packs.size() - used > 1) return;
        best = std::max(best, 4 - missing - extra);
    };
    for (int i = 1; i <= 7; i++)
        target(i, i + 9, i + 18);
    for (int i : {0, 9, 18}) {
        target(i + 1, i + 4, i + 7);
        for (int j : {0, 9, 18})
            if (j != i) {
                target(i + 1, j + 4, 27 - i - j + 7);
                for (int k = 1; k <= 5; k++)
                    target(i + k, j + k + 1, 27 - i - j + k + 2, 1);
            }
    }
    return best;
}
struct Judge {
    const View &v;
    bool standard;
    int m;
    Counts pool{};
    Judge(const View &v, bool standard, int m) : v(v), standard(standard), m(m) {
        for (int i = 0; i < (standard ? 34 : 27); ++i)
            if (i / 9 != m) pool[i] = 4 - v.hand[i] - v.visible[i];
        if (standard)
            for (auto p : v.packs)
                if (!p.offer) pool[p.tile] -= 4;
    }

    Rating rate(Counts h, const vector<Pack> &packs, Counts *draws = nullptr) const {
        mahjong::tile_t cards[13]{}, tiles[34]{};
        int n = 0, eyes = 0, pairs = 0, pairLive = 0, links = 0;
        for (int i = 0; i < 34; i++) {
            tiles[i] = mahjong::make_tile("1324"[i / 9] - '0', i % 9 + 1);
            if (h[i] < 0 || h[i] > 4 || n + h[i] > 13) throw std::logic_error("attack hand");
            for (int j = 0; j < h[i]; j++)
                cards[n++] = tiles[i];
            if (!h[i]) continue;
            pairs += h[i] / 2;
            if (h[i] % 2) pairLive += pool[i];
            if (i % 3 == 1 && h[i] >= 2) eyes++;
            if (h[i] >= 2) links += 6;
            if (i < 27) {
                if (i % 9 < 8 && h[i + 1]) links += 5;
                if (i % 9 < 7 && h[i + 2]) links += 2;
                if (i % 9 >= 2 && i % 9 <= 6) links += 2;
            }
        }
        if (n + 3 * packs.size() != 13) throw std::logic_error("attack standing count");
        mahjong::useful_table_t useful{};
        int normal = mahjong::regular_shanten(cards, n, &useful);
        int seven = packs.empty() ? 6 - pairs : 99;
        int distance = std::min(normal, seven);
        int live = 0;
        Rating r;
        r.distance = distance;
        int gain = 0;
        for (int t = 0; t < 34; t++) {
            int count = pool[t];
            if (count <= 0) continue;
            if (!(distance == normal && useful[tiles[t]]) && !(distance == seven && h[t] % 2)) continue;
            live += count;
            if (distance) {
                if (draws) (*draws)[t] = count;
                continue;
            }
            int self, claim;
            if (standard) {
                // Only the last publicly exposed copy counts as fourth.
                bool fourth = count == 1 && !h[t];
                self = evaluate(h, packs, t, v.seat, v.wind, true, fourth, false, false).total;
                claim = evaluate(h, packs, t, v.seat, v.wind, false, fourth, false, false).total;
                if (self < 8) self = 0;
                if (claim < 8) claim = 0;
            } else {
                ++h[t];
                self = claim = regional::points(h, packs, m, v.gold);
                --h[t];
            }
            if (self && draws) (*draws)[t] = count;
            if (self) r.liveSelf += count;
            if (claim) r.liveClaim += count;
            gain += count * (standard ? (self ? 3 * (8 + self) : 0) + (claim ? 2 * (24 + claim) : 0)
                                      : (self ? 60 + 30 * self : 0));
        }
        // Heuristic units, not predicted points. Once structurally ready,
        // score only actual legal waits under ordinary draw/claim conditions.
        int value = -160 * normal + 4 * std::min(live, 45) + links;
        if (!standard && m >= 0) {
            int suits[3]{}, triples = 0, duos = 0;
            bool chow = false;
            for (auto p : packs) {
                suits[p.tile / 9] += 3;
                chow |= p.type == 1;
                triples += p.type != 1;
            }
            for (int t = 0; t < 27; t++) {
                suits[t / 9] += h[t];
                triples += h[t] >= 3;
                duos += h[t] == 2;
            }
            int pure = *std::max_element(suits, suits + 3);
            value += std::max(0, pure - 9) * 92;
            if (!chow) value += std::max(0, 2 * triples + duos - 4) * 45;
        }
        if (!standard && m < 0 && !eyes) value -= 130;
        if (standard) {
            int p = pattern(h, packs, pool);
            if (!packs.empty() && p < 3) value -= 110;
            int suits[4]{};
            for (auto pack : packs)
                suits[pack.tile / 9] += 3;
            for (int i = 0; i < 34; i++)
                suits[i / 9] += h[i];
            int majority = std::max({suits[0], suits[1], suits[2]});
            value += std::max({p * 115, (majority - 7) * 82, (majority + suits[3] - 8) * 69});
        }
        if (!distance) {
            value = (r.liveSelf + r.liveClaim) ? 200 + gain : -180 + links;
        } else if (seven < 6) {
            int pairValue = -160 * seven + 4 * pairLive + links + (standard ? 145 : (m < 0 ? 45 : 25));
            value = std::max(value, pairValue);
        }
        r.score = value;
        return r;
    }
};
Decision opening(const View &v) {
    const auto &legal = v.legal;
    int best = -10000;
    string pick;
    for (auto &a : legal) {
        auto h = v.hand;
        int cost = 0;
        if (v.phase == "SWAP") {
            for (int pos : {5, 8, 11}) {
                int t = parse(a.substr(pos, 2));
                cost += 30 * (v.hand[t] - 1) + 8 * (v.hand[t] - h[t]);
                --h[t];
            }
        } else {
            int suit = string("WBT").find(a[5]);
            for (int i = suit * 9; i < suit * 9 + 9; i++)
                h[i] = 0;
        }
        int score = -cost;
        for (int t = 0; t < 27; t++)
            if (h[t]) {
                score +=
                    12 * h[t] + (h[t] >= 2 ? 30 : 0) + (h[t] >= 3 ? 65 : 0) + (h[t] >= 4 ? 180 : 0);
                if (t % 9 < 8 && h[t + 1]) score += 8;
                if (t % 9 < 7 && h[t + 2]) score += 4;
            }
        if (score > best) {
            best = score;
            pick = a;
        }
    }
    return {pick, "优先保留对子、刻子和相邻牌"};
}
} // namespace

DiscardInfo discardInfo(const View &v, int missing, int discard) {
    auto h = v.hand;
    if (discard < 0 || discard >= 27 || !h[discard]) throw std::invalid_argument("discard");
    --h[discard];
    DiscardInfo info{};
    info.distance = Judge(v, false, missing).rate(h, v.packs, &info.draws).distance;
    return info;
}

// Count unseen ways to form a pung or chow with this discard. A single
// wait remains possible even without a chow. No furiten in these rules.
int exposure(const View &v, int s, int t, bool standard) {
    if (v.retired.at(s) || s == v.seat || v.lack[s] == t / 9) return 0;
    auto unseen = [&](int x) {
        for (auto p : v.packs)
            if (standard && !p.offer && p.tile == x) return 0;
        return std::max(0, 4 - v.visible.at(x) - v.hand.at(x));
    };
    int n = unseen(t), ways = n * n + n;
    if (t < 27) {
        for (int i = t - 2; i <= t; ++i)
            if (i >= 0 && i / 9 == t / 9 && (i + 2) / 9 == t / 9) {
                int product = 1;
                for (int j = i; j <= i + 2; ++j)
                    if (j != t) product *= unseen(j);
                ways += product;
            }
    }
    const auto &river = v.discarded[s], &open = v.exposed[s];
    int drops = std::accumulate(river.begin(), river.end(), 0);
    int groups = std::accumulate(open.begin(), open.end(), 0) / 3;
    int pressure = std::clamp(drops + 3 * groups - 5, 0, 17);
    // Same-suit exposure increases the cost of feeding a potential flush.
    int suit = std::accumulate(open.begin() + t / 9 * 9,
                               open.begin() + std::min(34, t / 9 * 9 + 9), 0);
    return pressure * ways * (river[t] ? 2 : 5) * (suit >= 6 ? 3 : 2) / 100;
}

Decision attack(const View &v, bool standard, int missing, bool defend) {
    if (missing < -1 || missing > 2 || (standard && missing != -1))
        throw std::invalid_argument("missing suit");
    auto &legal = v.legal;
    if (legal.empty()) throw std::invalid_argument("no action");
    if (legal.size() == 1) return {legal.front(), "only"};
    for (auto a : {"HU", "SHOW", "TAKE"})
        if (std::find(legal.begin(), legal.end(), a) != legal.end()) return {a, "rule"};
    if (!standard) {
        if (v.phase == "SWAP" || v.phase == "LACK") {
            return opening(v);
        }
        if (missing >= 0) {
            for (auto &a : legal)
                if (a.find("GANG ") == 0) return {a, "杠分与补摸"};
            for (int i = missing * 9; i < missing * 9 + 9; i++)
                if (v.hand[i]) return regional::choose(v, missing);
        }
    }
    Judge judge(v, standard, missing);
    Counts risk{};
    if (defend)
        for (int t = 0; t < 34; ++t)
            if (v.hand[t])
                for (int s = 0; s < 4; ++s)
                    risk[t] += exposure(v, s, t, standard);
    Rating best;
    string choice;
    for (auto &a : legal) {
        auto h = v.hand;
        auto packs = v.packs;
        std::istringstream in(a);
        string op, x, y;
        in >> op >> x >> y;
        int bonus = 0;
        if (op == "CHI") {
            int mid = parse(x);
            ++h[v.tile];
            for (int i = mid - 1; i <= mid + 1; i++)
                --h[i];
            packs.push_back({1, mid, v.tile - mid + 2});
        } else if (op == "PENG") {
            h[v.tile] -= 2;
            packs.push_back({2, v.tile, (v.seat + 4 - v.actor) % 4});
        } else if (op == "OPEN")
            continue; // BU also draws, without locking future discards.
        else if (op == "BUGANG" || op == "GANG" || op == "BU") {
            int t = x.empty() ? v.tile : parse(x);
            if (h[t] == 1) {
                --h[t];
                for (auto &p : packs)
                    if (p.type == 2 && p.tile == t) p.type = 3;
            } else {
                h[t] -= v.actor == v.seat ? 4 : 3;
                packs.push_back({3, t, v.actor == v.seat ? 0 : 1});
            }
            bonus = 150;
        }
        auto consider = [&](int discard) {
            if (discard >= 0) --h[discard];
            auto r = judge.rate(h, packs);
            if (discard >= 0) ++h[discard];
            if (missing >= 0 && discard >= 0) {
                if (h[discard] >= 3)
                    r.score -= 380;
                else if (h[discard] == 2)
                    r.score -= 70;
                r.score += v.visible[discard] * 7;
            }
            if (defend && discard >= 0) {
                int left = standard ? v.left[v.seat] : v.left[0] / 4;
                int weight = r.liveSelf + r.liveClaim ? 1 : r.distance == 1 ? 3 : 5;
                if (left <= 3 && !r.liveSelf && !r.liveClaim) weight += 6;
                r.penalty = risk[discard] * weight / 6;
                r.score -= r.penalty;
            }
            r.score += bonus;
            if (op == "CHI" || op == "PENG") r.score -= standard ? 32 : (missing < 0 ? 8 : -90);
            if (r.score > best.score) {
                best = r;
                choice = a;
            }
        };
        if (op == "CHI" || op == "PENG") {
            if (standard)
                consider(parse(op == "CHI" ? y : x));
            else
                for (int t = 0; t < 27; t++)
                    if (h[t]) consider(t);
        } else
            consider(op == "PLAY" ? parse(x) : -1);
    }
    if (choice.empty()) throw std::logic_error("no rated action");
    string reason = "按常规形和七对估算，操作后结构向听 " + std::to_string(best.distance);
    if (!best.distance)
        reason += "。常态自摸听口未见 " + std::to_string(best.liveSelf) + " 张，接和听口未见 " +
                  std::to_string(best.liveClaim) + " 张";
    if (!standard && (choice == "PENG" || choice.find("CHI ") == 0)) reason += "（含后续试弃）";
    if (defend)
        reason += "。按弃牌、副露及未见搭子权衡，试弃风险扣分 " +
                  std::to_string(best.penalty) + "（排序用）";
    return {choice, reason};
}
} // namespace mingju
