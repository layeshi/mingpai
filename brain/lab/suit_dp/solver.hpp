#pragma once
#include "../switching/switch.hpp"
#include "../../src/b15_mates.hpp"
#include <unordered_map>
namespace mingju::regional::suit_dp {
using Nine = array<int, 9>;
struct Budget {};
inline unsigned key(const Nine &h) {
    unsigned a = 0;
    for (int i = 0; i < 9; i++) {
        if (h[i] < 0 || h[i] > 4)
            throw std::logic_error("suit count");
        a += h[i] * fit::power[i];
    }
    return a;
}
struct Solver {
    int suit;
    Nine stock{};
    array<double, 9> draw{}, up{}, others{};
    std::unordered_map<uint64_t, double> memo;
    explicit Solver(const View &v, int s) : suit(s) {
        auto y = infer<8>(pace::encode(v), pace::csPace);
        plans::Supply pool(v);
        double turns = std::clamp(14. * y[6], 0., double(v.left[0]));
        double plays = std::clamp(54. * y[7], 0., double(v.left[0] + 6));
        for (int i = 0; i < 9; i++) {
            int t = 9 * s + i;
            if ((stock[i] = pool.n[t]) == 0)
                continue;
            draw[i] = turns * pool.draw[t] / stock[i];
            up[i] = plays * pool.chi[t] / (3 * stock[i]);
            others[i] = plays * 2 * pool.give[t] / (3 * stock[i]);
        }
        memo.reserve(256);
    }
    // The stopping event has unit mass. A declined event leads back to the
    // same state. Successful events consume a copy and remove one off-suit tile.
    double score(const Nine &h, const Nine &n, int off) {
        unsigned id = key(h);
        uint64_t k = uint64_t(id) | (uint64_t(key(n)) << 21) | (uint64_t(off) << 42);
        auto it = memo.find(k);
        if (it != memo.end())
            return it->second;
        if (memo.size() >= 12000)
            throw Budget{};
        double reward = 0, rate = 1;
        if (!off) {
            unsigned waits = waits::lookup(id).next[waits::Eye];
#ifdef VERIFY_SUIT_DP
            Counts hfull{};
            for (int t = 0; t < 9; t++)
                hfull[t] = h[t];
            int remaining = std::accumulate(h.begin(), h.end(), 0);
            if (remaining % 3 != 1 || remaining > 10)
                throw std::logic_error("pure hand size");
            vector<Pack> p((13 - remaining) / 3, Pack{1, 1, 1});
            for (int t = 0; t < 9; t++)
                if (n[t]) {
                    ++hfull[t];
                    bool wins = points(hfull, p, -1) == 6;
                    --hfull[t];
                    if (wins != bool(waits & (1u << t)))
                        throw std::logic_error("pure wait mismatch");
                }
#endif
            for (int i = 0; i < 9; i++)
                if (n[i] && (waits & (1u << i))) {
                    reward += n[i] * (3 * draw[i] + up[i] + others[i]);
                    rate += n[i] * (draw[i] + up[i] + others[i]);
                }
        } else {
            array<std::pair<double, double>, 27> events{};
            int count = 0;
            auto add = [&](double gain, double mass) {
                if (gain > 0 && mass > 0)
                    events.at(count++) = {gain, mass};
            };
            for (int i = 0; i < 9; i++)
                if (n[i]) {
                    auto left = n;
                    --left[i];
                    auto take = h;
                    ++take[i];
                    add(score(take, left, off - 1), n[i] * draw[i]);
                    double pung = 0;
                    if (h[i] >= 2) {
                        auto next = h;
                        next[i] -= 2;
                        pung = score(next, left, off - 1);
                        add(pung, n[i] * others[i]);
                    }
                    double best = pung;
                    for (int a = std::max(0, i - 2); a <= std::min(6, i); a++) {
                        auto next = take;
                        if (--next[a] < 0 || --next[a + 1] < 0 || --next[a + 2] < 0)
                            continue;
                        best = std::max(best, score(next, left, off - 1));
                    }
                    add(best, n[i] * up[i]);
                }
            std::sort(events.begin(), events.begin() + count, std::greater<>());
            for (int i = 0; i < count; i++) {
                auto [v, w] = events[i];
                if (v * rate <= reward)
                    break;
                reward += v * w;
                rate += w;
            }
        }
        double value = reward / rate;
        if (!std::isfinite(value) || value < 0 || value > 3)
            throw std::logic_error("suit value");
        if (memo.size() >= 12000)
            throw Budget{};
        memo.emplace(k, value);
        return value;
    }
    double evaluate(const View &v, int discard) {
        Nine h{};
        int off = 0;
        for (auto &p : v.packs)
            if (p.tile / 9 != suit)
                return 0;
        for (int t = 0; t < 27; t++) {
            int n = v.hand[t] - (t == discard);
            if (t / 9 == suit)
                h[t % 9] = n;
            else
                off += n;
        }
        if (std::accumulate(h.begin(), h.end(), off) + 3 * int(v.packs.size()) != 13)
            throw std::logic_error("wrong size");
        return score(h, stock, off);
    }
};
struct Choice {
    int mode = 0, suit = -1, off = 0, states = 0;
    string alt;
    double before = 0, after = 0;
    bool limited = false;
    Choice(const View &v, const string &base) {
        if (v.lack[v.seat] >= 0 || v.fan.total > 0 || v.legal.size() < 2 || v.left[0] < 2 ||
            v.packs.empty())
            return;
        suit = v.packs[0].tile / 9;
        bool chow = false;
        for (auto &p : v.packs) {
            if (p.tile / 9 != suit)
                return;
            chow |= p.type == 1;
        }
        if (!chow)
            return;
        for (int t = 0; t < 27; t++)
            if (t / 9 != suit)
                off += v.hand[t];
        bool discard = v.actor == v.seat;
        if (off == 0 || off > 3 + discard)
            return;
        if (discard) {
            for (auto &a : v.legal)
                if (a.find("PLAY ") != 0)
                    return;
            if (parse(base.substr(5)) / 9 != suit)
                return;
        } else {
            if (v.phase != "PLAY" || (v.tile / 9 != suit && base == "PASS"))
                return;
            for (auto &a : v.legal)
                if (a != "PASS" && !balance::width::call(a))
                    return;
        }
        Solver dp(v, suit);
        try {
            if (discard) {
                before = dp.evaluate(v, parse(base.substr(5)));
                auto x = actor::Observation(v).choices();
                double best = -1.e30;
                for (size_t j = 0; j < v.legal.size(); j++) {
                    auto &a = v.legal[j];
                    int t = parse(a.substr(5));
                    if (t / 9 == suit)
                        continue;
                    auto q = transition::score(transition::estimate(x[j], 794), later::fixed,
                                               actor::forward(x[j], 785)[0], false);
                    if (q > best) {
                        best = q;
                        alt = a;
                        after = dp.evaluate(v, t);
                    }
                }
            } else {
                for (auto &a : v.legal) {
                    double value = 0;
                    if (a == "PASS")
                        value = dp.evaluate(v, -1);
                    else if (v.tile / 9 == suit) {
                        auto u = balance::width::postClaim(v, a);
                        for (auto &p : u.legal) {
                            int t = parse(p.substr(5));
                            if (t / 9 != suit) {
                                value = dp.evaluate(u, t);
                                break;
                            }
                        }
                    }
                    if (a == base)
                        before = value;
                    if (value > after) {
                        after = value;
                        alt = a;
                    }
                }
            }
            if (!alt.empty() && alt != base && after - before >= .005)
                mode = discard ? 1 : (alt == "PASS" ? 2 : 3);
        } catch (const Budget &) {
            limited = true;
        }
        states = dp.memo.size();
    }
};
} // namespace mingju::regional::suit_dp
