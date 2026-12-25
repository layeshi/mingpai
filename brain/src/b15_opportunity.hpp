#pragma once
#include "b15_waits.hpp"
#include "b15_expert_rank.hpp"
#include "b15_claim.hpp"
namespace mingju::regional::waits {
namespace ex = balance::experts;
using Row = array<float, 128>;
struct Opportunity {
    float draw = 0, give = 0, highDraw = 0, highGive = 0, fast = 0, bigFast = 0, copies = 0,
          highCopies = 0;
    float quality = 0, win = 0, high = 0, danger = 0;
    void add(float p, const Opportunity &z) {
        draw += p * z.draw;
        give += p * z.give;
        highDraw += p * z.highDraw;
        highGive += p * z.highGive;
        fast += p * z.fast;
        bigFast += p * z.bigFast;
        copies += p * z.copies;
        highCopies += p * z.highCopies;
        quality += p * z.quality;
        win += p * z.win;
        high += p * z.high;
        danger += p * z.danger;
    }
};
inline Opportunity evaluate(Mask mask, const plans::Supply &pool, int incoming, float horizon) {
    Opportunity z;
    for (unsigned bits = mask.win; bits; bits &= bits - 1) {
        int t = __builtin_ctz(bits);
        int n = pool.n[t] - (incoming == t);
        if (n <= 0)
            continue;
        float ratio = float(n) / pool.n[t];
        bool high = mask.high & (1u << t);
        z.draw += pool.draw[t] * ratio;
        z.give += pool.give[t] * ratio;
        z.fast += pool.fast[t] * ratio;
        z.copies += n;
        if (high) {
            z.highDraw += pool.draw[t] * ratio;
            z.highGive += pool.give[t] * ratio;
            z.bigFast += pool.fast[t] * ratio;
            z.highCopies += n;
        }
    }
    float opp = 1.5f * (z.give + z.fast), big = 1.5f * (z.highGive + z.bigFast);
    float rate = z.draw + opp;
    if (rate > 0) {
        float time = (1 - std::exp(-horizon * rate)) / rate;
        z.win = time * rate;
        z.high = time * (z.highDraw + big);
        z.quality =
            time * (3 * z.draw + opp + 5 * (3 * z.highDraw + big)) + .65f * z.win + 1.8f * z.high;
    }
    return z;
}
inline Row describe(const View &v, const ex::Option &o, const plans::Supply &pool) {
    auto h = v.hand;
    auto p = v.packs;
    bool claim = balance::width::call(o.action);
    if (claim) {
        auto w = balance::width::postClaim(v, o.action);
        h = w.hand;
        p = w.packs;
    } else if (o.action.find("BU ") == 0) {
        int t = parse(o.action.substr(3));
        if (h[t] == 1) {
            --h[t];
            for (auto &m : p)
                if (m.type == 2 && m.tile == t)
                    m.type = 3;
        } else {
            h[t] -= v.actor == v.seat ? 4 : 3;
            p.push_back({3, t, 1});
        }
    }
    if (o.discard >= 0)
        --h[o.discard];
    State state(h, p);
    float horizon = std::min(5.f, .25f * v.left[0]);
    auto now = state.masks();
    Opportunity base = evaluate(now, pool, -1, horizon);
    Opportunity draw{}, pong{}, chow{};
    for (int t = 0; t < 27; t++) {
        if (!pool.n[t] || (now.win & (1u << t)))
            continue;
        auto best = [&](State s) {
            Opportunity top;
            for (int i = 0; i < 27; i++)
                if (h[i]) {
                    s.change(i, -1);
                    auto z = evaluate(s.masks(), pool, t, std::max(.25f, horizon - .65f));
                    s.change(i, 1);
                    z.danger = pool.risk[i];
                    z.quality -= 2.f * z.danger;
                    if (z.quality > top.quality)
                        top = z;
                }
            return top;
        };
        auto next = state;
        next.change(t, 1);
        draw.add(pool.draw[t], best(next));
        if (h[t] >= 2) {
            auto taken = state;
            taken.claim(t, false);
            taken.change(t, -2);
            h[t] -= 2;
            pong.add(.5f * (pool.give[t] + pool.fast[t]), best(taken));
            h[t] += 2;
        }
        Opportunity top;
        for (int c = t - 1; c <= t + 1; c++)
            if (c >= 0 && c / 9 == t / 9 && c % 9 >= 1 && c % 9 <= 7) {
                int a = c - 1 + (t == c - 1), b = c + 1 - (t == c + 1);
                if (!h[a] || !h[b])
                    continue;
                auto taken = state;
                taken.claim(c, true);
                taken.change(a, -1);
                taken.change(b, -1);
                --h[a];
                --h[b];
                auto z = best(taken);
                ++h[a];
                ++h[b];
                if (z.quality > top.quality)
                    top = z;
            }
        chow.add(pool.chi[t], top);
    }
    Row result{};
    auto &x = o.x;
    int j = 0;
    auto add = [&](float f) { result.at(j++) = f; };
    array<float, 8> q{};
    for (int k = 0; k < 8; k++) {
        q[k] = std::inner_product(x.begin(), x.end(), ex::csExperts[0][k], 0.f);
        add(q[k]);
    }
    for (int k : {0,  1,  2,  3,  4,  5,  6,  7,   8,   9,   10,  11,  12,  13,  14,  15,  16,  17, 18,
                  19, 20, 21, 22, 23, 24, 25, 26,  27,  28,  29,  30,  31,  32,  33,  34,  73,  74, 75,
                  76, 83, 84, 88, 89, 95, 96, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170})
        add(x[k]);
    for (auto z : {base, draw, pong, chow}) {
        for (float f : {z.draw, z.give, z.highDraw, z.highGive, z.fast, z.bigFast, z.copies * .1f,
                        z.highCopies * .1f, z.quality, z.win, z.high, z.danger})
            add(f);
    }
    for (float a : {x[43], x[4], x[74], float(claim)})
        for (auto z : {base, draw, pong, chow})
            add(a * z.quality);
    if (j != 128)
        throw std::logic_error("opportunity width");
    return result;
}
inline float teacher(const ex::Option &o) {
    auto &x = o.x;
    array<float, 5> q{};
    for (int k = 0; k < 5; k++)
        q[k] = std::inner_product(x.begin(), x.end(), ex::csExperts[0][k], 0.f);
    float u = q[0] + .01f * (55 * q[1] + 180 * q[2] - 220 * q[3] - 15 * q[4]);
    return x[161] + .01f * (100 * (u - x[161]));
}
inline vector<int> supported(const vector<ex::Option> &list) {
    vector<int> ids;
    for (int k : {161, 0, 160, 162, 163, 164, 165}) {
        int j = ex::pick(list, k);
        if (std::find(ids.begin(), ids.end(), j) == ids.end())
            ids.push_back(j);
    }
    std::stable_sort(ids.begin(), ids.end(),
                     [&](int a, int b) { return teacher(list[a]) > teacher(list[b]); });
    return ids;
}
} // namespace mingju::regional::waits
