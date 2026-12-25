#pragma once
#include "b15_open.hpp"
#include "value_net.hpp"
namespace mingju::regional::exchange {
#include "scSwap.inc"
#include "scLack.inc"
using Entry = std::array<float, 176>;
inline Entry encode(const View &v, const string &a) {
    Entry f{};
    bool swap = v.phase == "SWAP";
    auto x = balance::opening(v, a);
    std::copy(x.begin(), x.end(), f.begin());
    int j = x.size(), s = string("WBT").find(a[5]);
    auto add = [&](float z) { f.at(j++) = z; };
    auto y = swap ? infer<8>(x, scSwap) : infer<8>(x, scLack);
    for (float z : y)
        add(z);
    add(s == 0);
    add(s == 1);
    add(s == 2);
    add(v.seat == 0);
    auto gift = v.exchanged.sent;
    auto h = v.hand;
    if (swap)
        for (int pos : {5, 8, 11}) {
            int t = parse(a.substr(pos, 2));
            ++gift[t];
            --h[t];
        }
    int g = -1, r = -1;
    for (int t = 0; t < 27; t++) {
        if (gift[t])
            g = t / 9;
        if (v.exchanged.received[t])
            r = t / 9;
    }
    add(g == s);
    add(r == s);
    add(g == r);
    add(g / 2.f);
    add(r / 2.f);
    int link = 0, adj = 0, pair = 0, run = 0;
    for (int i = 0; i < 9; i++) {
        int t = g * 9 + i, n = gift[t];
        add(n / 2.f);
        add(h[t] / 3.f);
        link += h[t] * n;
        if (i > 0)
            adj += h[t - 1] * n;
        if (i < 8)
            adj += h[t + 1] * n;
        pair += n >= 2;
        run += n && i < 7 && gift[t + 1] && gift[t + 2];
    }
    add(link / 4.f);
    add(adj / 5.f);
    add(pair);
    add(run);
    for (int z = 0; z < 3; z++) {
        int k = (s + z) % 3, n = 0, q = 0, e = 0, d = 0, key = 0, edges = 0;
        for (int i = 0; i < 9; i++) {
            int t = k * 9 + i;
            n += h[t];
            q += h[t] >= 2;
            e += h[t] >= 3;
            d += h[t] * (v.exchanged.received[t] > 0);
            edges += h[t] * (i == 0 || i == 8);
            key += h[t] * fit::power[i];
        }
        auto zf = fit::shapes(key);
        auto best = zf.fit[4][fit::Any];
        add(n / 10.f);
        add(q / 5.f);
        add(e / 3.f);
        add(d / 5.f);
        add(edges / 4.f);
        add(n == 0);
        add(n >= 8);
        add(best.held / 10.f);
        add((n - zf.fit[2][fit::None].held) / 6.f);
        add((n - zf.fit[2][fit::Any].held) / 6.f);
        add(k == g);
        add(k == r);
    }
    return f;
}
} // namespace mingju::regional::exchange
