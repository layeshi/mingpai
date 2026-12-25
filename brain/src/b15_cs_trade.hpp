#pragma once
#include <numeric>
#include <array>
namespace mingju::regional::balance {
#include "csTrade.inc"
inline float styleScore(const std::array<float, 256> &x, const std::array<float, 8> &q, int style) {
    float win = q[1], high = q[2], loss = q[3], cost = q[4], prior = x[203], chi = x[189],
          pung = x[190];
    float danger = x[180], top = x[181], left = x[0], wait = x[37], big = x[161], small = x[160];
    const std::array<float, 48> f{prior,
                                  q[0] - prior,
                                  win,
                                  high,
                                  -loss,
                                  -cost,
                                  -danger,
                                  -top,
                                  chi,
                                  pung,
                                  small,
                                  big,
                                  x[162],
                                  x[163],
                                  x[181] - x[224],
                                  x[180] - x[223],
                                  left * big,
                                  left * small,
                                  left * danger,
                                  left * top,
                                  wait * danger,
                                  wait * top,
                                  big * danger,
                                  small * danger,
                                  pung * left,
                                  chi * left,
                                  chi * small,
                                  pung * small,
                                  pung * big,
                                  chi * big,
                                  x[204] - prior,
                                  x[67],
                                  x[148],
                                  x[149],
                                  x[144],
                                  x[145],
                                  x[146],
                                  x[147],
                                  x[140],
                                  x[141],
                                  x[16],
                                  x[21],
                                  x[32],
                                  x[27],
                                  x[26],
                                  x[138],
                                  x[139],
                                  x[38]};
    return std::inner_product(f.begin(), f.end(), csTradeWeights[style], 0.f);
}
} // namespace mingju::regional::balance
