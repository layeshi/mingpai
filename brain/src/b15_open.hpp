#pragma once
#include "regional.hpp"
#include "suit_fit.hpp"
#include <algorithm>
#include <cmath>
namespace mingju::regional::balance {
using Open = std::array<float, 96>;
// Symmetric encoding of the two other suits, plus suit retained after an
// exchange (or removed at declaration), and structure offered downstream.
inline Open opening(const View &v, const string &a) {
    bool swap = v.phase == "SWAP";
    int s = string("WBT").find(a[5]);
    Counts h = v.hand, g{};
    if (swap)
        for (int pos : {5, 8, 11}) {
            int t = parse(a.substr(pos, 2));
            --h[t];
            ++g[t];
        }
    struct Shape {
        int n = 0, pair = 0, triple = 0, kong = 0, run = 0, gap = 0, adj = 0, odd = 0, solo = 0,
            edge = 0, loose = 0;
        int fit[5]{}, eye[5]{};
    };
    auto shape = [](const Counts &hand, int suit) {
        Shape c;
        int k = 0;
        for (int i = 0; i < 9; i++) {
            int t = suit * 9 + i, n = hand[t];
            if (!n)
                continue;
            k += fit::power[i] * n;
            c.n += n;
            c.pair += n / 2;
            c.triple += n >= 3;
            c.kong += n == 4;
            c.odd += n % 2;
            c.edge += std::abs(i - 4) * n;
            c.run += i < 7 && hand[t + 1] && hand[t + 2];
            c.gap += i < 7 && hand[t + 2];
            c.adj += i < 8 && hand[t + 1];
            if (n == 1) {
                c.solo += (!(i && hand[t - 1]) && !(i < 8 && hand[t + 1]));
                c.loose += (!(i && hand[t - 1]) && !(i < 8 && hand[t + 1]) &&
                            !(i >= 2 && hand[t - 2]) && !(i < 7 && hand[t + 2]));
            }
        }
        auto r = fit::shapes(k);
        for (int j = 0; j < 5; j++) {
            c.fit[j] = r.fit[j][fit::None].held;
            c.eye[j] = r.fit[j][fit::Any].held;
        }
        return c;
    };
    Shape p = shape(h, (s + 1) % 3), q = shape(h, (s + 2) % 3), r = shape(h, s), gift = shape(g, s);
    if (p.n < q.n || (p.n == q.n && p.eye[4] < q.eye[4]))
        std::swap(p, q);
    Open x{};
    int j = 0;
    auto add = [&](float z) { x.at(j++) = z; };
    for (auto &c : {p, q, r, gift}) {
        add(c.n / 9.f);
        add(c.pair / 4.f);
        add(c.triple / 2.f);
        add(c.kong);
        add(c.odd / 6.f);
        add(c.edge / 24.f);
        add(c.adj / 5.f);
        add(c.gap / 5.f);
        add(c.run / 3.f);
        add(c.solo / 5.f);
        add(c.loose / 4.f);
        for (int i = 1; i <= 3; i++) {
            add((c.n - c.fit[i]) / 6.f);
            add((c.n - c.eye[i]) / 6.f);
        }
        add(c.n == 0);
        add(c.n >= 7);
        add(c.n >= 9);
    }
    for (auto pair : {std::pair{p, q}, std::pair{p, r}, std::pair{q, r}}) {
        auto &l = pair.first, &m = pair.second;
        int good = 0;
        for (int i = 0; i <= 4; i++)
            good = std::max({good, l.eye[i] + m.fit[4 - i], l.fit[i] + m.eye[4 - i]});
        add((14 - good) / 10.f);
        add((l.n + m.n - good) / 6.f);
        add((l.pair + m.pair) / 6.f);
        add((l.triple + m.triple) / 3.f);
        add(std::max(l.n, m.n) / 10.f);
    }
    add(v.seat / 3.f);
    return x;
}
} // namespace mingju::regional::balance
