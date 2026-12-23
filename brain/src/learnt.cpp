#include "learnt.hpp"
#include "attack.hpp"
#include "regional.hpp"
#include <algorithm>
#include <stdexcept>

namespace mingju::regional {
namespace {
// Maximum overlap with a target shape, and ranks that could improve the overlap.
// Missing tiles are unconstrained here. Check actual waits with the rules below.
struct Fit {
    int held = 0;
    unsigned improve = 0;
    void add(int n, unsigned mask) {
        if (n > held)
            *this = {n, mask};
        else if (n == held)
            improve |= mask;
    }
};
enum Eye { None, Any, Jiang };
struct Suit {
    Fit fit[5][3]; // required melds, pair restriction
};
constexpr int power[] = {1, 5, 25, 125, 625, 3125, 15625, 78125, 390625};

// Base-5 keys encode only this player's nine counts. Collisions merely evict.
Suit shapes(unsigned key) {
    struct Entry {
        unsigned key;
        Suit value;
    };
    static thread_local Entry cache[8192]{};
    auto &entry = cache[(key * 2654435761u) >> 19];
    if (key && entry.key == key)
        return entry.value;
    Suit result{};
    if (!key) {
        result.fit[0][Any].improve = 511;
        result.fit[0][Jiang].improve = 146; // ranks 2, 5, 8
        for (int n = 1; n <= 4; ++n)
            for (auto &f : result.fit[n])
                f.improve = 511;
        return result;
    }
    int i = 0;
    while (key / power[i] % 5 == 0)
        ++i;
    int copies = key / power[i] % 5;
    result = shapes(key - power[i]); // leave one unused
    int pair = std::min(2, copies);
    auto rest = shapes(key - power[i] * pair);
    for (int n = 0; n <= 4; ++n) {
        auto f = rest.fit[n][None];
        unsigned mask = f.improve | (pair == 1 ? 1u << i : 0u);
        result.fit[n][Any].add(pair + f.held, mask);
        if (i % 3 == 1)
            result.fit[n][Jiang].add(pair + f.held, mask);
    }
    auto meld = [&](unsigned smaller, int used, unsigned needed) {
        auto next = shapes(smaller);
        for (int n = 1; n <= 4; ++n)
            for (int p = 0; p < 3; ++p) {
                auto f = next.fit[n - 1][p];
                result.fit[n][p].add(used + f.held, needed | f.improve);
            }
    };
    int count = std::min(3, copies);
    meld(key - count * power[i], count, count == 3 ? 0 : 1u << i);
    for (int start = std::max(0, i - 2); start <= std::min(6, i); ++start) {
        unsigned smaller = key, mask = 0;
        int used = 0;
        for (int j = start; j <= start + 2; ++j) {
            if (key / power[j] % 5) {
                smaller -= power[j];
                ++used;
            } else
                mask |= 1u << j;
        }
        meld(smaller, used, mask);
    }
    entry = {key, result};
    return result;
}

Decision opening(const View &v, const Weights &w) {
    bool swap = v.phase == "SWAP";
    int best = -1000000;
    string pick;
    for (auto &action : v.legal) {
        int suit = int(string("WBT").find(action[5]));
        auto h = v.hand;
        int value = 0;
        if (swap) {
            for (int pos : {5, 8, 11}) {
                int t = parse(action.substr(pos, 2));
                value -= w.gift * (v.hand[t] - h[t]);
                --h[t];
            }
        }
        auto structure = [&](const Counts &cards) {
            int score = 0;
            for (int t = 9 * suit; t < 9 * suit + 9; ++t) {
                if (cards[t] >= 2)
                    score += w.openingPair;
                if (cards[t] >= 3)
                    score += w.openingTriplet * (cards[t] - 2);
                if (t % 9 < 8 && cards[t] && cards[t + 1])
                    score += w.openingLink;
                if (t % 9 < 7 && cards[t] && cards[t + 2])
                    score += w.openingLink / 2;
            }
            return score;
        };
        for (int t = 9 * suit; t < 9 * suit + 9; ++t)
            value -= h[t] * w.shortSuit;
        value -= structure(v.hand);
        if (swap)
            value += structure(h);
        if (value > best) {
            best = value;
            pick = action;
        }
    }
    return {pick, "按清缺张数、对子、刻子与相邻牌权衡"};
}

struct Rank {
    const View &v;
    const Weights &w;
    int missing;
    Counts pool{}, danger{};
    Rank(const View &v, const Weights &w) : v(v), w(w), missing(v.lack[v.seat]) {
        for (int t = 0; t < 27; ++t) {
            if (t / 9 != missing)
                pool[t] = 4 - v.hand[t] - v.visible[t];
            if (v.hand[t])
                for (int s = 0; s < 4; ++s)
                    danger[t] += exposure(v, s, t, false);
        }
    }
    int live(unsigned mask) const {
        int n = 0;
        for (; mask; mask &= mask - 1)
            n += pool[__builtin_ctz(mask)];
        return n;
    }
    struct Score {
        int value;
        string route;
        int outs;
    };
    Score rate(Counts &h, const vector<Pack> &packs, int discard) const {
        bool sc = missing >= 0;
        int k = 4 - int(packs.size()), target = 3 * k + 2;
        int singles = 0, duos = 0, triples = 0, pairs = 0;
        unsigned one = 0, two = 0, odd = 0;
        int fixed = 0;
        bool chow = false;
        for (auto &p : packs) {
            fixed |= 1 << (p.tile / 9);
            chow |= p.type == 1;
        }
        Suit suits[3]{};
        for (int s = 0; s < 3; ++s) {
            if (s == missing)
                continue;
            int key = 0;
            for (int i = 0; i < 9; ++i) {
                int t = 9 * s + i, n = h[t];
                key += n * power[i];
                singles += n >= 1;
                duos += n >= 2;
                triples += n >= 3;
                pairs += n / 2;
                if (n == 1)
                    one |= 1u << t;
                if (n == 2)
                    two |= 1u << t;
                if (n % 2)
                    odd |= 1u << t;
            }
            suits[s] = shapes(key);
        }
        // Allocate the standing melds and the one pair across eligible suits.
        Fit ordinary;
        for (int eye = 0; eye < 3; ++eye) {
            if (eye == missing)
                continue;
            int a = (eye + 1) % 3, b = (eye + 2) % 3;
            for (int i = 0; i <= k; ++i) {
                auto x = suits[eye].fit[i][sc ? Any : Jiang];
                for (int j = 0; j <= k - i; ++j) {
                    if ((a == missing && j) || (b == missing && k - i - j))
                        continue;
                    auto y = suits[a].fit[j][None], z = suits[b].fit[k - i - j][None];
                    ordinary.add(x.held + y.held + z.held, (x.improve << (9 * eye)) |
                                                               (y.improve << (9 * a)) |
                                                               (z.improve << (9 * b)));
                }
            }
        }
        Score best{-1000000, "", 0};
        unsigned waits = 0;
        auto attempt = [&](int need, unsigned mask, int bonus, const char *route) {
            if (need == 1)
                waits |= mask;
            int outs = live(mask);
            if (!outs)
                return;
            int value = -100 * need + w.outs * std::min(outs, 42) / (need + 1) + bonus;
            if (value > best.value)
                best = {value, route, outs};
        };
        attempt(target - ordinary.held, ordinary.improve, 0, sc ? "常规形" : "二五八将");
        for (int s = 0; s < 3; ++s) {
            if (s == missing || (fixed && fixed != (1 << s)))
                continue;
            auto f = suits[s].fit[k][Any];
            attempt(target - f.held, f.improve << (s * 9), w.flush, "清一色");
        }
        if (packs.empty())
            attempt(7 - pairs, odd, w.pairs, "七对");
        if (!chow) {
            int match = std::min(singles, k + 1) + std::min(duos, k + 1) + std::min(triples, k);
            unsigned mask = (duos <= k ? one : 0) | (triples < k ? two : 0);
            attempt(target - match, mask, w.pungs, "碰碰胡");
        }
        int n = 0, gain = 0;
        for (; waits; waits &= waits - 1) {
            int t = __builtin_ctz(waits);
            if (!pool[t])
                continue;
            ++h[t];
            int pay = points(h, packs, missing);
            --h[t];
            if (pay) {
                n += pool[t];
                gain += pay * pool[t];
            }
        }
        if (n) {
            int value = 20 + 12 * n + 8 * gain + 40 * (gain / n - 1);
            if (value > best.value)
                best = {value, "合法听口", n};
        }
        if (discard >= 0) {
            int risk = danger[discard] * w.risk / 100;
            if (!n && v.left[0] < 16)
                risk *= 2;
            best.value -= n ? risk / 4 : risk;
            if (h[discard] >= 2)
                best.value -= w.keepTriplet;
            else if (h[discard] == 1)
                best.value -= w.keepPair;
        }
        return best;
    }
};
} // namespace

Decision rankAction(const View &v, const Weights &w) {
    if (v.legal.empty())
        throw std::invalid_argument("no legal action");
    if (v.legal.size() == 1)
        return {v.legal.front(), "only"};
    for (auto op : {"HU", "SHOW"})
        if (std::find(v.legal.begin(), v.legal.end(), op) != v.legal.end())
            return {op, "rule"};
    if (v.phase == "SWAP" || v.phase == "LACK")
        return opening(v, w);
    int missing = v.lack[v.seat];
    if (missing >= 0) {
        for (auto &a : v.legal)
            if (a.find("GANG ") == 0)
                return {a, "杠分与补摸"};
        for (int t = missing * 9; t < missing * 9 + 9; ++t)
            if (v.hand[t])
                return choose(v, missing);
    }
    Rank rank(v, w);
    Rank::Score best{-2000000, "", 0};
    string pick;
    for (auto &a : v.legal) {
        auto h = v.hand;
        auto packs = v.packs;
        int bonus = 0;
        bool chi = a.find("CHI ") == 0;
        bool claim = chi || a == "PENG";
        if (claim) {
            int t = chi ? parse(a.substr(4)) : v.tile;
            ++h[v.tile];
            for (int i = -1; i <= 1; ++i)
                --h[t + (chi ? i : 0)];
            packs.push_back({chi ? 1 : 2, t, 1});
            bonus = w.claim;
        } else if (a.find("BU ") == 0) {
            int t = parse(a.substr(3));
            if (h[t] == 1) {
                --h[t];
                for (auto &p : packs)
                    if (p.type == 2 && p.tile == t)
                        p.type = 3;
            } else {
                h[t] -= v.actor == v.seat ? 4 : 3;
                packs.push_back({3, t, 1});
            }
            bonus = 75;
        } else if (a.find("OPEN ") == 0)
            continue; // BU avoids locking the hand
        auto consider = [&](int discard) {
            if (discard >= 0)
                --h[discard];
            auto score = rank.rate(h, packs, discard);
            if (discard >= 0)
                ++h[discard];
            score.value += bonus;
            if (score.value > best.value) {
                best = score;
                pick = a;
            }
        };
        if (claim) {
            for (int t = 0; t < 27; ++t)
                if (h[t])
                    consider(t);
        } else
            consider(a.find("PLAY ") == 0 ? parse(a.substr(5)) : -1);
    }
    if (pick.empty())
        throw std::logic_error("unrated action");
    if (best.route.empty())
        return {pick, "未找到有未见进张的路线，按风险与留牌权重排序"};
    return {pick, "按收益和风险权衡，优先" + best.route + "，该路线估计未见进张 " +
                      std::to_string(best.outs) + " 张"};
}
} // namespace mingju::regional
