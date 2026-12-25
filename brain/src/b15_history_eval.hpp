#pragma once
#include "b15_threat.hpp"
#include "value_net.hpp"
namespace mingju::regional::balance {
#include "scHistory.inc"
inline std::array<float, 5> updatedRisk(const View &v, int t, bool wide = false) {
    std::array<float, 5> total{};
    for (int s = 0; s < 4; s++) {
        if (s == v.seat || v.retired[s] || v.lack[s] == t / 9)
            continue;
        auto y = wide ? threat(v, s, t) : infer<8>(observations(v, s, t), scHistory);
        for (int i = 0; i < 5; i++)
            total[i] += y[i];
    }
    return total;
}
} // namespace mingju::regional::balance
