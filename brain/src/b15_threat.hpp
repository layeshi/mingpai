#pragma once
#include "b15_history.hpp"
#include "b15_dual.hpp"
namespace mingju::regional::balance {
#include "csThreat.inc"
#include "scThreat.inc"
inline std::array<float, 8> threat(const View &v, int s, int t) {
    auto input = observations(v, s, t);
    auto y = v.lack[v.seat] < 0 ? utility<192>(input, csThreat) : utility<192>(input, scThreat);
    for (int i = 0; i < 6; i++)
        y[i] = 1.f / (1.f + std::exp(-y[i]));
    return y;
}
} // namespace mingju::regional::balance
