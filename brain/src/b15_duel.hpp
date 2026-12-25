#pragma once
#include "b15_pace_rank.hpp"
#include "b15_horizon_rank.hpp"
namespace mingju::regional::duel {
using Row = array<float, 256>;
struct Pair {
    string parent, b14move;
    Row x{};
    bool valid = false;
};
inline bool usable(const string &op) {
    return op == "PASS" || balance::width::call(op) || op.find("PLAY ") == 0;
}
inline array<float, 72> profile(const View &v, const string &op) {
    auto u = balance::width::call(op) ? balance::width::postClaim(v, op) : v;
    auto play = balance::width::call(op) ? balanceAction(u, horizon::parent).action : op;
    auto h = u.hand;
    int t = play.find("PLAY ") == 0 ? parse(play.substr(5)) : -1;
    plans::Supply pool(u);
    if (t >= 0)
        --h[t];
    auto x = horizon::encode(u, h, u.packs, pool);
    auto y = balance::utility<256>(x, horizon::csHorizon);
    for (int i = 0; i < 6; i++)
        y[i] = 1.f / (1.f + std::exp(-y[i]));
    plans::Features part{};
    std::copy_n(x.begin(), 216, part.begin());
    auto z = infer<8>(part, balance::csB14After);
    auto risk = t >= 0 ? balance::jointPrediction(u, play) : array<float, 8>{};
    array<float, 72> f{};
    int j = 0;
    auto add = [&](float a) { f.at(j++) = a; };
    for (auto &group : {y, z, risk})
        for (float a : group)
            add(a);
    add(op == "PASS");
    add(op == "PENG");
    add(op.find("CHI ") == 0);
    add(t >= 0 ? pool.risk[t] : 0);
    add(t >= 0 ? pool.draw[t] : 0);
    add(t >= 0 ? pool.give[t] : 0);
    add(t >= 0 && t % 3 == 1);
    add(t >= 0 && h[t]);
    for (int i = 216; i < 256; i++)
        add(x[i]);
    if (j != 72)
        throw std::logic_error("duel profile");
    return f;
}
inline Pair compare(const View &v) {
    Pair p;
    p.parent = balanceAction(v, horizon::parent).action;
    if (!pace::eligible(v) || !usable(p.parent))
        return p;
    p.b14move = b14(v).action;
    if (!usable(p.b14move) || p.parent == p.b14move)
        return p;
    auto a = profile(v, p.parent), b = profile(v, p.b14move);
    auto time = infer<8>(pace::encode(v), pace::csPace);
    int j = 0;
    for (auto &f : {a, b})
        for (auto q : f)
            p.x.at(j++) = q;
    for (auto q : time)
        p.x.at(j++) = q;
    float high = std::max(a[1] + a[3], b[1] + b[3]);
    float danger = std::max(a[16], b[16]);
    for (float q :
         {v.left[0] / 54.f, v.packs.size() / 4.f, float(v.phase == "DISCARD"), float(v.seat == 0),
          float((v.seat + 4 - v.actor) % 4) / 3.f, high, danger, float(v.tile >= 0 && v.tile % 3 == 1)})
        p.x.at(j++) = q;
    for (float scale : {time[2], std::clamp(6 * high, 0.f, 1.f), std::clamp(10 * danger, 0.f, 1.f)})
        for (int i = 0; i < 32; i++)
            p.x.at(j++) = scale * (b[i] - a[i]);
    if (j != 256)
        throw std::logic_error("duel features");
    p.x[224] = v.actor != v.seat;
    p.valid = true;
    return p;
}
} // namespace mingju::regional::duel
