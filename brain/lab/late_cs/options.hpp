#pragma once
#include "../../src/b15_transition.hpp"
namespace mingju::regional::latecs {
struct Options {
    vector<actor::Features> rows;
    vector<size_t> ids;
    int base = -1;
    explicit Options(const View &v, const string &action) {
        if (v.lack[v.seat] >= 0 || v.actor != v.seat || v.legal.size() < 2 || v.left[0] > 20 ||
            v.fan.total > 0 || (v.phase != "DRAW" && v.phase != "DISCARD"))
            return;
        for (auto &a : v.legal)
            if (a.find("PLAY ") != 0)
                return;
        base = std::find(v.legal.begin(), v.legal.end(), action) - v.legal.begin();
        auto risk = balance::jointPrediction(v, action);
        if (risk[0] < .01f)
            return;
        rows = actor::Observation(v).choices();
        auto &x = rows.at(base);
        for (size_t i = 0; i < rows.size(); i++) {
            auto &y = rows[i];
            if (y[72] + .01f > x[72])
                continue;
            // Input 80-84 is all winning tiles. 85-89 is the high-scoring subset.
            // Compute the ordinary-only count separately for mixed waits.
            if (y[85] < x[85] || y[89] < x[89] || y[80] - y[85] < x[80] - x[85] ||
                y[84] - y[89] < x[84] - x[89])
                continue;
            ids.push_back(i);
        }
    }
};
using Input = array<float, 256>;
inline Input encode(const actor::Features &row) {
    Input x{};
    std::copy(row.begin(), row.end(), x.begin());
    int j = 224;
    for (int model : {794, 805, 810})
        for (float z : transition::estimate(row, model))
            x.at(j++) = z;
    for (float z : actor::forward(row, 785))
        x.at(j++) = z;
    return x;
}
} // namespace mingju::regional::latecs
