#pragma once
#include <algorithm>
#include <array>
#include <cmath>

namespace mingju::regional::balance {
#include "scContext.inc"
#include "scFrontier.inc"
inline std::array<float, 256> contextFeatures(const std::array<float, 256> &x) {
    constexpr std::array<int, 32> indices{0,   1,   2,   3,   4,   5,   6,   7,   8,   9,   37,
                                          47,  48,  106, 107, 110, 129, 130, 132, 134, 135, 188,
                                          189, 190, 191, 192, 198, 199, 203, 204, 205, 206};
    std::array<float, 256> out{};
    int j = 0;
    for (float c : {1.f, x[10] * 2 - 1, x[47], x[209], std::round(x[211] * 3) * .5f - 1, x[210],
                    std::clamp(3 * x[107], 0.f, 1.f), std::clamp(3 * x[188], 0.f, 1.f)})
        for (int i : indices)
            out[j++] = c * x[i];
    return out;
}
} // namespace mingju::regional::balance
