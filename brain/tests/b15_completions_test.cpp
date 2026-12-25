#include "../src/b15_completions.hpp"
#include "regional.hpp"
#include <iostream>
#include <random>
using namespace mingju::regional;
using namespace mingju::regional::balance;
int main() {
    int checks = 0, won = 0, high = 0;
    std::mt19937 rng(1599);
    for (int m : {-1, 2})
        for (int groups = 2; groups <= 4; groups++)
            for (int j = 0; j < 12; j++) {
                View v{};
                v.seat = 0;
                v.lack[2] = m;
                vector<Pack> p;
                Counts n{};
                for (int t = 0; t < 27; t++)
                    n[t] = 4;
                for (int i = 0; i < groups; i++) {
                    int t = (i + 6) % 9 + (j % 2 ? 9 : 0);
                    v.exposed[2][t] = 3;
                    p.push_back({2, t, 1});
                    n[t] -= 3;
                }
                int need = 13 - 3 * groups;
                vector<int> pool;
                for (int i = 0; i < need + 5; i++) {
                    int t;
                    do {
                        t = rng() % (m < 0 ? 27 : 18);
                    } while (n[t] == 0);
                    --n[t];
                    pool.push_back(t);
                }
                v.visible.fill(4);
                for (int t : pool)
                    --v.visible[t];
                for (int t = 0; t < (m < 0 ? 27 : 18); t++)
                    if (n[t]) {
                        auto f = completions::describe(v, 2, t);
                        int total = 0, hit = 0, big = 0;
                        for (unsigned mask = 0; mask < (1u << pool.size()); mask++)
                            if (__builtin_popcount(mask) == need) {
                                Counts h{};
                                ++h[t];
                                for (int i = 0; i < int(pool.size()); i++)
                                    if (mask & (1u << i))
                                        ++h[pool[i]];
                                int pay = points(h, p, m);
                                total++;
                                hit += pay > 0;
                                big += pay > 1;
                            }
                        if (f[0] != 1 || std::abs(f[7] * f[7] - float(hit) / total) > 1.e-6 ||
                            std::abs(f[8] - float(big) / std::max(hit, 1)) > 1.e-6)
                            throw std::logic_error(
                                "public multiset estimate differs from exhaustive combinations");
                        checks++;
                        won += hit;
                        high += big;
                    }
            }
    if (!won || !high)
        throw std::logic_error("empty probes");
    std::cout << checks << " probes, " << won << " wins, " << high << " high\n";
}
