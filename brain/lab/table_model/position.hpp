#pragma once
#include "../../src/b15_table.hpp"
namespace mingju::regional::tablemodel {
using Context = array<float, 32>;
// Build all three possible callers' feature vectors before any reply is observed.
inline array<Context, 3> context(const View &v, const Observation &x, const Estimates &y, int t) {
    array<Context, 3> result{};
    for (int r = 0; r < 3; r++) {
        auto &a = result[r];
        for (int j = 0; j < 8; j++)
            a[j] = y[r][t][j];
        for (int j = 0; j < 8; j++)
            a[j + 8] = x[r][t][j + 40];
        int s = (v.seat + 1 + r) % 4;
        float wait = 0, high = 0, pair = 0, pressure = 0, big = 0;
        for (int k = 0; k < 27; k++) {
            wait += y[r][k][3] / 27;
            high += y[r][k][4] / 27;
            pair += y[r][k][6];
            pressure += y[r][k][1];
            big += y[r][k][2];
        }
        size_t i = 16;
        for (float z : {float(r == 0), float(r == 1), float(r == 2), wait, high, pair, pressure, big,
                        std::accumulate(v.exposed[s].begin(), v.exposed[s].end(), 0) / 12.f,
                        float(v.seat == 0), float(s == 0), float(v.left[0] < 4), float(v.left[0] < 12),
                        float(v.left[0] < 24), float(v.left[0] < 36), 1.f})
            a.at(i++) = z;
    }
    return result;
}
} // namespace mingju::regional::tablemodel
