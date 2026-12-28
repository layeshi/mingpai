#pragma once
#include "regional.hpp"
#include "suit_fit.hpp"
#include <algorithm>
#include <cmath>

namespace mingju::regional::waits {
// Only complete suit decompositions are used. For each decomposition,
// store a mask of ranks that would complete it if added to the suit.
enum Route { Meld, Eye, Jiang, Pungs, PungsEye, Pairs, Total };
struct Suit {
    bool complete[Total]{};
    unsigned next[Total]{};
};
inline bool melds(int *a) {
    for (int i = 0; i < 9; i++)
        if (a[i]) {
            if (a[i] >= 3) {
                a[i] -= 3;
                bool ok = melds(a);
                a[i] += 3;
                if (ok)
                    return true;
            }
            if (i > 6 || !a[i + 1] || !a[i + 2])
                return false;
            --a[i];
            --a[i + 1];
            --a[i + 2];
            bool ok = melds(a);
            ++a[i];
            ++a[i + 1];
            ++a[i + 2];
            return ok;
        }
    return true;
}
inline void classify(int *a, bool *out) {
    int n = 0, pairs = 0, other = 0, odd = 0;
    for (int i = 0; i < 9; i++) {
        n += a[i];
        pairs += a[i] == 2;
        other += a[i] && a[i] != 2 && a[i] != 3;
        odd += a[i] % 2;
    }
    out[Pairs] = !odd;
    out[Pungs] = !other && !pairs;
    out[PungsEye] = !other && pairs == 1;
    if (n % 3 == 0)
        out[Meld] = melds(a);
    if (n % 3 == 2)
        for (int i = 0; i < 9; i++)
            if (a[i] >= 2) {
                a[i] -= 2;
                if (melds(a)) {
                    out[Eye] = true;
                    out[Jiang] |= i % 3 == 1;
                }
                a[i] += 2;
            }
}
inline Suit lookup(unsigned key) {
    struct Entry {
        unsigned tag;
        Suit suit;
    };
    static thread_local Entry cache[16384]{};
    auto &slot = cache[(key * 2654435761u) >> 18];
    if (slot.tag == key + 1)
        return slot.suit;
    int a[9];
    for (int i = 0; i < 9; i++)
        a[i] = key / fit::power[i] % 5;
    Suit s{};
    classify(a, s.complete);
    for (int i = 0; i < 9; i++)
        if (a[i] < 4) {
            bool result[Total]{};
            ++a[i];
            classify(a, result);
            --a[i];
            for (int j = 0; j < Total; j++)
                if (result[j])
                    s.next[j] |= 1u << i;
        }
    slot = {key + 1, s};
    return s;
}
struct Mask {
    unsigned win = 0, high = 0;
};
struct State {
    unsigned key[3]{}, exposed = 0;
    int packs = 0, chi = 0, nonJiang = 0, hidden = 0;
    State(const Counts &h, const vector<Pack> &p) {
        for (int t = 0; t < 27; t++)
            change(t, h[t]);
        for (auto m : p) {
            claim(m.tile, m.type == 1);
            hidden += !m.offer;
        }
    }
    void claim(int t, bool chow) {
        exposed |= 1u << (t / 9);
        ++packs;
        chi += chow;
        nonJiang += chow || t % 3 != 1;
    }
    void change(int t, int amount) {
        key[t / 9] += amount * fit::power[t % 9];
        if (t % 3 != 1) nonJiang += amount;
    }
    Mask masks() const {
        Mask r;
        Suit s[3]{lookup(key[0]), lookup(key[1]), lookup(key[2])};
        for (int i = 0; i < 3; i++) {
            auto &a = s[i];
            int j = (i + 1) % 3, k = (i + 2) % 3;
            auto &b = s[j].complete;
            auto &c = s[k].complete;
            auto normal = [&](int groups, int pair) {
                unsigned mask = 0;
                if (b[groups] && c[groups])
                    mask |= a.next[pair];
                if ((b[pair] && c[groups]) || (c[pair] && b[groups]))
                    mask |= a.next[groups];
                return mask;
            };
            unsigned big = 0;
            if (packs == 4 && !hidden) big |= a.next[Eye] * (!key[j] && !key[k]);
            if (!nonJiang)
                for (int rank : {1,4,7})
                    if (key[i] / fit::power[rank] % 5 < 4) big |= 1u << rank;
            if (!chi)
                big |= normal(Pungs, PungsEye);
            if (!packs && b[Pairs] && c[Pairs])
                big |= a.next[Pairs];
            if (!key[j] && !key[k] && !(exposed & ~(1u << i)))
                big |= a.next[Eye];
            r.high |= big << (9 * i);
            r.win |= (big | normal(Meld, Jiang)) << (9 * i);
        }
        return r;
    }
};
} // namespace mingju::regional::waits
