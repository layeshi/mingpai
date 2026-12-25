#pragma once
#include "../lab/belief/public.hpp"
#include <random>
namespace mingju::regional::belief {
#include "csBelief.inc"
using Matrix = array<array<double, 27>, 4>;
using Deal = array<array<int, 27>, 4>;
inline double ways(int n, int k) {
    if (k < 0 || k > n)
        return 0;
    double result = 1;
    for (int i = 0; i < k; i++)
        result *= double(n - i) / (i + 1);
    return result;
}
inline double mean(const Input &row, int n, int slots, int total) {
    if (n == 0)
        return 0;
    auto ptr = csBelief;
    auto h = dense<32>(row, ptr, true);
    auto g = dense<16>(h, ptr, true);
    auto z = dense<5>(g, ptr, false);
    double sum = 0, first = 0;
    for (int k = 0; k <= n; k++) {
        double mass = ways(slots, k) * ways(total - slots, n - k) * std::exp(double(z[k]));
        sum += mass;
        first += k * mass;
    }
    return first / sum;
}
struct Model {
    Matrix expected{};
    array<int, 4> slots{};
    array<int, 27> n{};
    template <class F>
    Model(const Public &v, F input)
        : slots{v.slots[0], v.slots[1], v.slots[2], v.remaining}, n(v.unseen) {
        if (v.status)
            throw std::logic_error("unknown public capacity");
        int total = std::accumulate(slots.begin(), slots.end(), 0);
        for (int t = 0; t < 27; t++)
            if (n[t]) {
                double wall = 0;
                for (int s = 0; s < 3; s++) {
                    auto x = input(s, t);
                    expected[s][t] = std::max(.00001, mean(x, n[t], slots[s], total));
                    wall += x[257];
                }
                expected[3][t] = n[t] * std::clamp(wall / 3, .001, 1.);
            }
        for (int iter = 0; iter < 48; iter++) {
            for (int s = 0; s < 4; s++) {
                auto &row = expected[s];
                double factor = slots[s] / std::accumulate(row.begin(), row.end(), 0.);
                for (auto &q : row)
                    q *= factor;
            }
            for (int t = 0; t < 27; t++)
                if (n[t]) {
                    double sum = 0;
                    for (auto &row : expected)
                        sum += row[t];
                    for (auto &row : expected)
                        row[t] *= n[t] / sum;
                }
            double worst = 0;
            for (int s = 0; s < 4; s++)
                worst = std::max(
                    worst,
                    std::abs(std::accumulate(expected[s].begin(), expected[s].end(), 0.) - slots[s]));
            if (worst < 1e-8)
                break;
        }
    }
    Model(const View &v, const Public &info)
        : Model(info, [&](int s, int t) { return info.encode(v, s, t); }) {}
    Deal sample(std::mt19937 &rng) const {
        return allocate(rng, [](int, const auto &draw) { return draw(); });
    }
    template <class Select> Deal allocate(std::mt19937 &rng, Select select) const {
        Deal result{};
        result[3] = n;
        int order[3]{0, 1, 2};
        std::shuffle(order, order + 3, rng);
        for (int j = 0; j < 3; j++) {
            int s = order[j], need = slots[s];
            double dp[28][14]{}, weight[27][5]{};
            dp[0][0] = 1;
            for (int t = 0; t < 27; t++) {
                int count = result[3][t];
                weight[t][0] = 1;
                if (count) {
                    double rest = expected[3][t];
                    for (int k = j + 1; k < 3; k++)
                        rest += expected[order[k]][t];
                    double odds = std::clamp(expected[s][t] / std::max(1.e-9, rest), 1.e-6, 1.e6);
                    for (int k = 1; k <= count; k++)
                        weight[t][k] = weight[t][k - 1] * odds * (count + 1 - k) / k;
                }
                for (int r = 0; r <= need; r++)
                    for (int k = 0; k <= std::min(count, r); k++)
                        dp[t + 1][r] += weight[t][k] * dp[t][r - k];
            }
            auto draw = [&]() {
                array<int, 27> h{};
                int need = slots[s];
                for (int t = 26; t >= 0 && need; t--) {
                    if (!(dp[t + 1][need] > 0))
                        throw std::logic_error("invalid placement");
                    double needle = std::generate_canonical<double, 32>(rng) * dp[t + 1][need];
                    int hit = -1;
                    for (int k = 0; k <= std::min(result[3][t], need); k++) {
                        double p = weight[t][k] * dp[t][need - k];
                        if (p <= 0)
                            continue;
                        hit = k;
                        if ((needle -= p) <= 0)
                            break;
                    }
                    if (hit < 0)
                        throw std::logic_error("missing placement");
                    h[t] = hit;
                    need -= hit;
                }
                if (need != 0)
                    throw std::logic_error("missing slots");
                return h;
            };
            result[s] = select(s, draw);
            for (int t = 0; t < 27; t++)
                if ((result[3][t] -= result[s][t]) < 0)
                    throw std::logic_error("overdrawn simulation");
        }
        return result;
    }
};
} // namespace mingju::regional::belief
