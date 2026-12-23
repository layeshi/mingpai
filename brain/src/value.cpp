#include "value.hpp"
#include "b12.hpp"
#include "regional.hpp"
#include "suit_fit.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace mingju::regional {
using namespace fit;
namespace {
int unseen(const View &v, int t) {
    return 4 - v.hand[t] - v.visible[t];
}
int sum(const Counts &h, int suit = -1) {
    int start = suit < 0 ? 0 : 9 * suit;
    return std::accumulate(h.begin() + start, h.begin() + start + (suit < 0 ? 27 : 9), 0);
}
int groups(const Counts &open) {
    int n = 0;
    for (int x : open)
        n += x - (x == 4);
    return n / 3;
}
} // namespace

RiskInput riskInput(const View &v, int s, int t) {
    const Counts &open = v.exposed[s], &river = v.discarded[s];
    int suit = t / 9, rank = t % 9, n = unseen(v, t);
    int age = v.lastDiscard[t] ? v.lastTurn[s] - v.lastDiscard[t] : 60;
    int near = 0, ways = 0, live = 0;
    for (int i = -2; i <= 2; ++i)
        if (i && rank + i >= 0 && rank + i < 9)
            near += river[t + i];
    for (int i = std::max(0, rank - 2); i <= std::min(6, rank); ++i) {
        int product = 1;
        for (int j = i; j <= i + 2; ++j)
            if (j != rank)
                product *= unseen(v, suit * 9 + j);
        ways += product;
        live += product != 0;
    }
    int other = sum(open) - sum(open, suit);
    int normal = sum(river) - (v.lack[s] < 0 ? 0 : sum(river, v.lack[s]));
    return {v.left[0] / 55.f,
            normal / 12.f,
            groups(open) / 4.f,
            sum(open, suit) / 9.f,
            other / 9.f,
            float(other == 0),
            sum(river, suit) / 7.f,
            float(river[t] > 0),
            near / 5.f,
            n / 3.f,
            float(n >= 2),
            float(n == 3),
            ways / 36.f,
            live / 3.f,
            float(ways == 0),
            float(rank % 3 == 1),
            std::abs(rank - 4) / 4.f,
            float(age < 0),
            float(age <= 4),
            float(age <= 10),
            float(age < 60),
            float(normal == 0),
            float(groups(open) >= 3),
            float(groups(open) == 4)};
}

HandInput handInput(const View &v, Counts h, const vector<Pack> &packs) {
    int missing = v.lack[v.seat];
    int k = 4 - int(packs.size()), target = 3 * k + 2;
    int active = 0, pressure = 0;
    int supply[3]{};
    for (int s = 0; s < 4; ++s)
        if (s != v.seat && !v.retired[s]) {
            if (v.lack[s] >= 0)
                ++supply[v.lack[s]];
            ++active;
            pressure += groups(v.exposed[s]);
        }
    Counts pool{};
    Suit suits[3]{};
    int singles = 0, duos = 0, triples = 0, pairs = 0, dead = 0, shortPair = 0;
    int fixed = 0, links = 0, isolated = 0, canKong = 0, edge = 0;
    bool chow = false;
    unsigned one = 0, two = 0, odd = 0;
    for (auto p : packs) {
        fixed |= 1 << (p.tile / 9);
        chow |= p.type == 1;
        canKong += p.type == 2 && unseen(v, p.tile);
    }
    for (int s = 0; s < 3; ++s) {
        if (s == missing)
            continue;
        int key = 0;
        for (int i = 0; i < 9; ++i) {
            int t = 9 * s + i, n = h[t];
            pool[t] = unseen(v, t);
            if (!n)
                continue;
            key += n * power[i];
            ++singles;
            duos += n >= 2;
            triples += n >= 3;
            canKong += n == 3 && pool[t];
            pairs += n / 2;
            if (n == 1)
                one |= 1u << t;
            if (n == 2) {
                two |= 1u << t;
                dead += !pool[t];
                shortPair += pool[t] == 1;
                edge += (i == 0 || i == 8) && pool[t] > 0;
            }
            if (n % 2)
                odd |= 1u << t;
            links += (i < 8 && h[t + 1]) + (i < 7 && h[t + 2]);
            isolated += n == 1 && !(i > 0 && h[t - 1]) && !(i < 8 && h[t + 1]) &&
                        !(i > 1 && h[t - 2]) && !(i < 7 && h[t + 2]);
        }
        suits[s] = shapes(key);
    }
    auto live = [&](unsigned mask) {
        int n = 0;
        for (; mask; mask &= mask - 1)
            n += pool[__builtin_ctz(mask)];
        return n;
    };
    auto ordinary = allocate(suits, k, missing);
    int normal = target - ordinary.held;
    int flush = 15, suit = -1;
    unsigned pure = 0;
    for (int s = 0; s < 3; ++s) {
        if (s == missing || (fixed && fixed != (1 << s)))
            continue;
        auto f = suits[s].fit[k][Any];
        unsigned mask = f.improve << (9 * s);
        if (target - f.held < flush || (target - f.held == flush && live(mask) > live(pure))) {
            flush = target - f.held;
            suit = s;
            pure = mask;
        }
    }
    int seven = packs.empty() ? 7 - pairs : 9;
    int pung =
        chow ? 10 : target - std::min(singles, k + 1) - std::min(duos, k + 1) - std::min(triples, k);
    unsigned addPung = (duos <= k ? one : 0) | (triples < k ? two : 0);
    unsigned waits = (normal == 1 ? ordinary.improve : 0) | (flush == 1 ? pure : 0) |
                     (pung == 1 ? addPung : 0) | (seven == 1 ? odd : 0);
    int total = 0, big = 0, maxPay = 0, types = 0, available = 0, outer = 0;
    for (; waits; waits &= waits - 1) {
        int t = __builtin_ctz(waits);
        ++h[t];
        int pay = points(h, packs, missing);
        --h[t];
        if (pay) {
            maxPay = std::max(maxPay, pay);
            total += pool[t];
            big += (pay > 1) * pool[t];
            types += pool[t] > 0;
            available += supply[t / 9] * pool[t];
            outer += (t % 9 == 0 || t % 9 == 8) * pool[t];
        }
    }
    int outs = live(ordinary.improve);
    int best = std::min({normal, flush, seven, pung});
    // Table progress, standard/flush/pung/seven-pair fits, live pairs, shapes
    // and rule-checked waits. Indices 1, 37, 38 also enter the ranking directly.
    return {v.left[0] / 55.f,
            active / 3.f,
            pressure / 8.f,
            k / 4.f,
            normal / 6.f,
            outs / 40.f,
            float(normal == 2),
            float(normal == 1),
            std::min(8, flush) / 8.f,
            live(pure) / 25.f,
            float(flush <= 3),
            float(flush == 2),
            float(flush == 1),
            suit < 0 ? 0.f : supply[suit] / 3.f,
            suit < 0 ? 0.f : sum(pool, suit) / 30.f,
            float(suit >= 0),
            pung / 10.f,
            chow ? 0.f : live(addPung) / 30.f,
            float(pung <= 3),
            float(pung == 2),
            float(pung == 1),
            float(!chow),
            seven / 9.f,
            packs.empty() ? live(odd) / 30.f : 0.f,
            float(seven <= 2),
            dead / 3.f,
            shortPair / 4.f,
            live(two) / 8.f,
            edge / 3.f,
            duos / 6.f,
            triples / 3.f,
            canKong / 3.f,
            links / 12.f,
            isolated / 7.f,
            best / 6.f,
            float(best == 2),
            float(maxPay > 0),
            float(total > 0),
            total / 10.f,
            big / 7.f,
            maxPay / 6.f,
            types / 4.f,
            available / 12.f,
            outer / 6.f,
            float(total == 1),
            float(total >= 4),
            float(big > 0),
            float(v.left[0] < 6)};
}

namespace {
#include "b13_weights.inc"

template <size_t Out, size_t In>
array<float, Out> dense(const array<float, In> &input, const float *&w, bool relu) {
    array<float, Out> result{};
    for (auto x : input) {
        for (size_t j = 0; j < Out; ++j)
            result[j] += x * w[j];
        w += Out;
    }
    for (float &x : result) {
        x += *w++;
        if (relu)
            x = std::max(x, 0.f);
    }
    return result;
}
template <size_t Out, size_t In, size_t N>
array<float, Out> infer(const array<float, In> &input, const float (&weights)[N]) {
    static_assert(N == (In + 1) * 32 + 33 * 16 + 17 * Out);
    auto w = weights;
    auto h = dense<32>(input, w, true);
    auto g = dense<16>(h, w, true);
    auto y = dense<Out>(g, w, false);
    for (size_t i = 0; i < std::min<size_t>(Out, 6); ++i)
        y[i] = 1.f / (1.f + std::exp(-y[i]));
    return y;
}

struct Cost {
    float hit = 0, big = 0, kong = 0, pung = 0;
};
Cost danger(const View &v, int t, const ValueModel &model) {
    Cost d;
    for (int s = 0; s < 4; ++s) {
        if (s == v.seat || v.lack[s] == t / 9 || v.retired[s])
            continue;
        auto x = riskInput(v, s, t);
        auto y = infer<4>(x, model.risk);
        d.hit += y[0];
        d.big += y[1];
        d.kong += unseen(v, t) == 3 ? y[2] : 0;
        d.pung += unseen(v, t) >= 2 ? y[3] : 0;
    }
    return d;
}
} // namespace

Decision valueAction(const View &v, const Style &style) {
    return valueAction(v, style, v.lack.at(v.seat) < 0 ? csModel : scModel);
}

Decision valueAction(const View &v, const Style &style, const ValueModel &model) {
    if (v.legal.empty())
        throw std::invalid_argument("no legal action");
    if (v.legal.size() == 1)
        return {v.legal.front(), "only"};
    auto has = [&](const string &op) {
        return std::find(v.legal.begin(), v.legal.end(), op) != v.legal.end();
    };
    if (has("HU"))
        return {"HU", "rule"};
    if (has("SHOW"))
        return {"SHOW", "rule"};
    if (v.phase == "SWAP" || v.phase == "LACK")
        return b12(v);
    int missing = v.lack.at(v.seat);
    bool sc = missing >= 0;
    // Style is exported in hundredths, in select_value.FIELDS order.
    array<float, 12> factors{};
    std::transform(style.begin(), style.end(), factors.begin(), [](int n) { return n / 100.f; });
    const float win = factors[0], self = factors[1], risk = factors[2], interrupt = factors[3],
                feed = factors[4], pung = factors[5], chow = factors[6], kong = factors[7],
                check = factors[8], readyBonus = factors[9], outs = factors[10],
                keepTriplet = factors[11];
    Cost costs[27]{};
    for (int t = 0; t < 27; ++t)
        if (v.hand[t])
            costs[t] = danger(v, t, model);
    float best = -1e6f;
    string pick, why;
    if (sc) {
        for (const auto &a : v.legal)
            if (a.find("GANG ") == 0)
                return {a, "杠分与补摸"};
        if (sum(v.hand, missing)) {
            for (auto &a : v.legal) {
                int t = parse(a.substr(5));
                auto d = costs[t];
                float value = -d.hit - d.big - d.kong - feed * d.pung;
                if (value > best) {
                    best = value;
                    pick = a;
                }
            }
            return {pick, "依据当前公开牌，清缺时减少放铳和送杠风险"};
        }
    }
    for (auto &a : v.legal) {
        auto h = v.hand;
        auto packs = v.packs;
        bool chi = a.find("CHI ") == 0;
        bool claim = chi || a == "PENG";
        float bonus = 0;
        if (claim) {
            int t = chi ? parse(a.substr(4)) : v.tile;
            ++h[v.tile];
            for (int i = -1; i <= 1; ++i)
                --h[t + (chi ? i : 0)];
            packs.push_back({chi ? 1 : 2, t, 1});
            bonus = chi ? chow : pung;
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
            bonus = .12f;
        } else if (a.find("OPEN ") == 0)
            continue;
        auto consider = [&](int t) {
            if (t >= 0)
                --h[t];
            auto x = handInput(v, h, packs);
            // Cumulative win thresholds, self draws, future kong receipts and readiness.
            // The final ranking includes defensive preferences and is not a payout forecast.
            const auto [won, big, four, eight, drawn, bigDrawn, gang, checkScore] =
                infer<8>(x, model.hand);
            float extra = sc ? (x[1] * 3 - 1) : 2;
            float high = sc ? big + 2 * four + 4 * eight : 5 * big;
            float value = win * won + high + self * extra * (drawn + (sc ? 2 : 5) * bigDrawn);
            if (sc)
                value += kong * 6 * gang + check * 4 * checkScore;
            value += readyBonus * x[37] + outs * x[38];
            if (t >= 0) {
                auto d = costs[t];
                float cost = d.hit + (sc ? 1.5f : 5.f) * d.big;
                value -= risk * cost + interrupt * d.hit * std::max(0.f, value) +
                         feed * (d.pung + 8 * d.kong);
                if (h[t] >= 2)
                    value -= keepTriplet;
                ++h[t];
            }
            value += bonus;
            if (value > best) {
                best = value;
                pick = a;
                why = x[37] ? "保留合法听口，兼顾和牌收益与放铳风险"
                            : "按牌形和公开牌权衡后续收益与放铳风险";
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
        throw std::logic_error("no rated action");
    return {pick, why};
}
} // namespace mingju::regional
