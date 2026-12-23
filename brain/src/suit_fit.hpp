#pragma once
#include <algorithm>

namespace mingju::regional::fit {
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
inline Suit shapes(unsigned key) {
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

// Allocate the standing melds and the one pair across eligible suits.
inline Fit allocate(const Suit (&suits)[3], int k, int missing) {
    Fit ordinary;
    for (int eye = 0; eye < 3; ++eye) {
        if (eye == missing)
            continue;
        int a = (eye + 1) % 3, b = (eye + 2) % 3;
        for (int i = 0; i <= k; ++i) {
            auto x = suits[eye].fit[i][missing >= 0 ? Any : Jiang];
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
    return ordinary;
}
} // namespace mingju::regional::fit
