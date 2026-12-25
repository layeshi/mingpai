#pragma once
#include <numeric>
#include "b15_closing.hpp"
namespace mingju::regional::balance::offerwin {
inline bool offered(const View &v) {
    return v.lack[v.seat] >= 0 && v.phase == "PLAY" && v.seat != v.actor && v.fan.total > 0 &&
           std::find(v.legal.begin(), v.legal.end(), "HU") != v.legal.end() &&
           std::none_of(v.legal.begin(), v.legal.end(), [](auto &a) { return a.find("GANG ") == 0; });
}
inline PolicyFeatures encode(const View &v) {
    Board board(v);
    auto &b = board;
    auto h = v.hand;
    auto &packs = v.packs;
    float current = v.fan.total;
    float cost = 0, forced = 0, danger = 0, ownKong = 0, upgrade = 0, exposure = 0;
    float draw = 0, give = 0, any = 0, copies = 0, maxPay = 0, self = 0, take = 0, high = 0,
          highDraw = 0;
    float many = 0, shortSuit = 0, passed = 0, offered = 0;
    for (int i = 0; i < 27; i++) {
        auto &d = b.odds[i];
        danger += d.stock * d.risk;
        exposure += d.stock * (d.big + 2 * d.pure);
        if (i / 9 == b.m) {
            cost += d.stock * (d.risk + d.big + 2 * d.pure);
            forced += d.stock;
        }
        if (h[i] == 3)
            ownKong += d.give + 2 * b.active * d.stock;
        for (auto &p : packs)
            if (p.type == 2 && p.tile == i)
                upgrade += b.active * d.stock;
        ++h[i];
        int q = points(h, packs, b.m);
        --h[i];
        if (!q)
            continue;
        if (!b.unseen(i))
            continue;
        maxPay = std::max(maxPay, float(q));
        float rel = q / current;
        ++any;
        copies += b.unseen(i);
        draw += d.stock;
        give += d.give;
        self += d.stock * rel;
        take += d.give * rel;
        if (q >= 2) {
            high += d.give;
            highDraw += d.stock;
        }
        for (int j = 1; j <= 3; j++) {
            int s = (v.seat + j) % 4;
            if (v.retired[s])
                continue;
            if (v.lack[s] == i / 9)
                many += d.stock * rel;
            if (v.discarded[s][i])
                passed += d.stock;
            if (v.lack[s] == b.m)
                shortSuit += d.stock;
            offered += d.give * (s == v.actor && v.lack[s] == i / 9);
        }
    }
    int gap = 0;
    for (int i = v.actor; i != v.seat;) {
        i = (i + 1) % 4;
        gap += !v.retired[i];
    }
    int left = v.left[0], rivals = b.active;
    float rounds = left < gap ? 0 : 1 + (left - gap) / (1 + rivals);
    float end = 1.f / (1 + rounds), value = ready(h, packs, b.m) / current;
    float atRisk = 0, open = 0, openMax = 0, clearing = 0;
    for (int s = 0; s < 4; s++)
        if (s != v.seat && !v.retired[s]) {
            int tiles = std::accumulate(v.exposed[s].begin(), v.exposed[s].end(), 0);
            open += tiles / 12.f;
            openMax = std::max(openMax, tiles / 12.f);
            if (v.lack[s] == v.tile / 9)
                atRisk++;
            if (v.lastTurn[s] && v.river.tile.at(v.lastTurn[s] - 1) % 27 / 9 == v.lack[s])
                clearing++;
        }
    auto route = routeInput(v, h, packs);
    auto prior = infer<8>(route, scRoutes);
    PolicyFeatures x{};
    int j = 0;
    auto add = [&](float a) { x.at(j++) = a; };
    for (float a : prior)
        add(a);
    for (float a : {current / 4,
                    1 / current,
                    rounds / 14,
                    left / 56.f,
                    gap / 3.f,
                    rivals / 3.f,
                    float(rivals == 1),
                    float(rivals == 2),
                    float(!rounds),
                    end,
                    value,
                    maxPay / current,
                    any / 4,
                    copies / 8,
                    draw,
                    give,
                    self,
                    take,
                    high,
                    highDraw,
                    forced,
                    cost,
                    danger,
                    exposure,
                    ownKong,
                    upgrade,
                    many,
                    shortSuit,
                    passed,
                    offered,
                    atRisk,
                    clearing,
                    open,
                    openMax,
                    float(v.previousLiability > 0),
                    v.previousLiability / 4.f,
                    float(v.hand[v.tile]),
                    float(v.visible[v.tile]),
                    float(v.exchanged.sent[v.tile]),
                    float(packs.size())})
        add(a);
    for (float a : {end, rounds / 10, rivals / 3.f, 1 / current, value, openMax, clearing / 3,
                    draw + give, float(v.previousLiability > 0), float(!rounds), float(rivals == 1)})
        for (float b : {draw, give, self, take, high, highDraw, forced, cost, danger, exposure, ownKong,
                        upgrade, many, shortSuit, copies / 8, value})
            add(a * b);
    if (j != 224)
        throw std::logic_error("bad width");
    add(current >= 2);
    for (float window : {1.f, 3.f, 6.f, 12.f, 18.f}) {
        float time = std::min(window, rounds);
        float rate = draw + .35f * give;
        float factor = (1 - std::exp(-time * rate)) / std::max(rate, .0001f);
        for (float a : {factor * rate, factor * draw, factor * self * rivals, factor * take,
                        factor * (self * rivals + .35f * take), factor * cost})
            add(a);
    }
    add(value * rivals);
    if (j != 256)
        throw std::logic_error("bad width");
    return x;
}
} // namespace mingju::regional::balance::offerwin
