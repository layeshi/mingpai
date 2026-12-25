#pragma once
#include "b13.hpp"
#include "b14.hpp"
#include "b15.hpp"
#include "b15_risk.hpp"
#include "value_net.hpp"
namespace mingju::regional::balance {
#include "b13_weights.inc"
#include "b14_forecast.inc"
#include "b14_weights.inc"
#include "scDanger.inc"
using Features = std::array<float, 320>;
struct Odds {
    float risk = 0, big = 0, pure = 0, gang = 0, peng = 0, give = 0, stock = 0, old = 0, oldBig = 0;
};
struct Action {
    string op;
    int t;
    Counts h;
    vector<Pack> p;
    RouteInput x{};
    array<float, 8> y{};
    float score = 0;
};
struct Board {
    const View &v;
    int m, active = 0;
    Odds odds[27];
    vector<Action> actions;
    int unseen(int t) const { return 4 - v.hand[t] - v.visible[t]; }
    explicit Board(const View &view) : v(view), m(v.lack[v.seat]) {
        for (int s = 0; s < 4; s++)
            if (s != v.seat && !v.retired[s])
                ++active;
        float stock = 0;
        for (int t = 0; t < 27; t++) {
            auto &z = odds[t];
            int n = unseen(t);
            if (!v.hand[t] && !n)
                continue;
            for (int s = 0; s < 4; s++)
                if (s != v.seat && !v.retired[s]) {
                    auto input = risk(v, s, t);
                    auto f = infer<8>(input, scDanger);
                    z.stock += n * std::clamp(f[7], .005f, 1.f) / active;
                    z.give += n ? f[5] : 0;
                    if (v.lack[s] == t / 9)
                        continue;
                    ForecastInput base{};
                    std::copy_n(input.begin(), base.size(), base.begin());
                    auto y = infer<6>(base, scForecast);
                    z.old += y[0];
                    z.oldBig += y[1] + 2 * y[2];
                    z.risk += f[0];
                    z.big += f[1];
                    z.pure += f[2];
                    if (n >= 2)
                        z.peng += f[4];
                    if (n >= 3)
                        z.gang += f[3];
                }
            stock += z.stock;
        }
        for (auto &d : odds)
            d.stock /= std::max(.1f, stock);
        for (auto &a : v.legal) {
            auto h = v.hand;
            auto p = v.packs;
            bool claim = a == "PENG";
            if (claim) {
                h[v.tile] -= 2;
                p.push_back({2, v.tile, 1});
            }
            auto add = [&](int t) {
                if (t >= 0)
                    --h[t];
                Action op{a, t, h, p};
                auto &x = op.x;
                x = routeInput(v, h, p);
                op.y = infer<8>(x, scRoutes);
                auto [win, big, pure, top, self, large, kong, check] = op.y;
                auto d = t < 0 ? Odds{} : odds[t];
                op.score = 2.5f * win + big + 2 * pure + 4 * top +
                           .05f * (active - 1) * (self + 2 * large) + 1.08f * kong + 2.8f * check +
                           .23f * x[37] + .08f * x[38] + .24f * x[76] + .07f * x[75] + .18f * x[27] +
                           .1f * x[80] - 1.95f * (d.old + d.oldBig) - .07f * (d.peng + 8 * d.gang) -
                           .34f * (t >= 0 && h[t] >= 2) + .15f * claim;
                if (a == "HU")
                    op.score = 2.875f;
                actions.push_back(op);
                if (t >= 0)
                    ++h[t];
            };
            if (claim) {
                for (int j = 0; j < 27; j++)
                    if (h[j])
                        add(j);
            } else if (a == "PASS" || a == "HU")
                add(-1);
            else if (a.find("PLAY ") == 0)
                add(parse(a.substr(5)));
        }
        std::stable_sort(actions.begin(), actions.end(),
                         [](auto &x, auto &y) { return x.score > y.score; });
    }
    Features features(const Action &o, bool ahead = true) const {
        Features x{};
        bool hu = o.op == "HU", pass = o.op == "PASS", claim = o.op == "PENG";
        auto h = o.h;
        int t = o.t;
        Odds d = t >= 0 ? odds[t] : Odds{};
        auto b = infer<8>(handInput(v, h, o.p), scModel.hand);
        int j = 0;
        auto add = [&](float z) { x.at(j++) = z; };
        for (auto z : o.x)
            add(z);
        for (auto y : {o.y, b}) {
            for (float z : y)
                add(z);
            add(y[0] + y[1] + 2 * y[2] + 4 * y[3] + (active - 1) * (y[4] + 2 * y[5]) + 6 * y[6] +
                4 * y[7]);
        }
        add(d.risk);
        add(d.big);
        add(d.pure);
        add(d.old);
        add(d.oldBig);
        add(d.peng);
        add(d.gang);
        add(d.give);
        add(t >= 0);
        add(claim);
        add(pass);
        add(hu);
        add(t >= 0 && h[t] >= 2);
        add(t >= 0 && h[t] == 1);
        add(t >= 0 && v.lastDiscard[t] > 0);
        add(t >= 0 ? unseen(t) / 3.f : 0);
        add(t >= 0 ? t / 26.f : 0);
        add(t >= 0 ? std::abs(t % 9 - 4) / 4.f : 0);
        add(claim && v.seat == (v.actor + 1) % 4);
        add(claim && v.seat == (v.actor + 3) % 4);
        float pair = 0, kong = 0, plus = 0, solo = 0, pairDraw = 0, triple = 0, upgrade = 0;
        float self = 0, ron = 0, sval = 0, rval = 0, wait = 0, live = 0, danger = 0, safe = 0, dead = 0;
        float pressure = 0, risky = 0, future = 0;
        float best = -1e5f;
        array<float, 12> draw{}, pon{};
        for (auto p : o.p)
            if (p.type == 2)
                upgrade += odds[p.tile].stock;
        View w = v;
        w.left[0] = std::max(0, v.left[0] - active - 1);
        auto p = o.p;
        for (int i = 0; i < 27; i++) {
            auto &z = odds[i];
            int u = unseen(i);
            if (h[i]) {
                danger += z.risk;
                safe += z.risk < .01f;
                risky += z.risk > .1f;
                future += z.risk + z.big + 2 * z.pure;
                if (h[i] == 1)
                    solo += z.give;
                if (h[i] == 2) {
                    pair += z.give;
                    pairDraw += z.stock;
                    dead += u == 0;
                }
                if (h[i] == 3) {
                    kong += z.give;
                    triple += z.stock;
                }
            }
            pressure += z.risk;
            if (!u || i / 9 == m)
                continue;
            ++h[i];
            int pay = points(h, p, m);
            if (pay) {
                self += z.stock;
                ron += z.give;
                sval += pay * z.stock;
                rval += pay * z.give;
                wait += pay > 1 ? z.give : 0;
                live += pay > 1 ? z.stock : 0;
                --h[i];
                continue;
            }
            if (!ahead) {
                --h[i];
                continue;
            }
            ++w.visible[i];
            auto next = [&](array<float, 12> &result, float prob, int skip) {
                float top = -1e6f;
                array<float, 12> opt{};
                for (int k = 0; k < 27; k++)
                    if (h[k] && k != skip) {
                        --h[k];
                        auto row = handInput(w, h, p);
                        auto y = infer<8>(row, scModel.hand);
                        auto &cost = odds[k];
                        float val = 2.5f * y[0] + y[1] + 2 * y[2] + 4 * y[3] + 1.1f * y[6] +
                                    2.8f * y[7] + row[37] * .23f + .08f * row[38] + .18f * row[27] -
                                    .34f * (h[k] >= 2) - 2 * (cost.risk + cost.big + 2 * cost.pure);
                        if (val > top) {
                            top = val;
                            opt = {1.f,  y[0], y[1],    y[2],    y[3],      y[4],
                                   y[6], y[7], row[37], row[38], cost.risk, val};
                        }
                        ++h[k];
                    }
                if (top > o.score) {
                    for (int k = 0; k < 11; k++)
                        result[k] += opt[k] * prob;
                    result[11] += (top - o.score) * prob;
                }
                best = std::max(best, top);
            };
            next(draw, z.stock, i);
            --h[i];
            if (h[i] == 2) {
                h[i] -= 2;
                p.push_back({2, i, 1});
                next(pon, z.give, -1);
                p.pop_back();
                h[i] += 2;
            }
            --w.visible[i];
        }
        for (float z : {pair,   kong,     plus,       solo,   pairDraw,
                        triple, upgrade,  self,       ron,    sval,
                        rval,   wait,     live,       danger, safe / 10,
                        dead,   pressure, risky / 10, future, std::max(0.f, best) / 5})
            add(z);
        for (auto &r : {draw, pon})
            for (float z : r)
                add(z);
        for (float f :
             {o.x[0], o.x[1], o.x[91], o.x[92], o.x[37], o.y[0], o.y[1], x[104] / 4, pressure})
            for (float a : {d.risk, d.big, d.pure, d.peng, d.gang, float(pass), float(claim), float(hu),
                            pair, kong, self, ron, draw[11], pon[11]})
                add(f * a);
        return x;
    }
};
inline bool branch(const View &v) {
    if (v.legal.size() < 2 || v.lack[v.seat] < 0)
        return false;
    for (int i = 0; i < 9; i++)
        if (v.hand[9 * v.lack[v.seat] + i])
            return false;
    for (auto &a : v.legal)
        if (a.find("GANG ") == 0 || (a == "HU" && (v.actor == v.seat || v.fan.total > 1)))
            return false;
    return true;
}
} // namespace mingju::regional::balance
