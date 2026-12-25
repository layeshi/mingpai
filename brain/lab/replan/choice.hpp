#pragma once
#include "../actor/returns.hpp"
#include "../../src/b15_paths_rank.hpp"
namespace mingju::regional::replan {
struct Choice {
    paths::Choice q;
    array<float, 2> score{};
    int best = 0;
    string op(int i) const {
        return i && q.options[i - 1].valid ? q.options[i - 1].move : q.parent;
    }
    explicit Choice(const View &v) : q(paths::options(v)) {
        float top = 0;
        constexpr auto w = actor::routes;
        for (int i = 0; i < 2; i++) {
            const auto &alt = q.options[i];
            if (!alt.valid)
                continue;
            auto x = alt.x;
            x[224] = 1;
            auto &model = paths::csPaths[1 + 3 * i];
            array<float, 8> y{};
            for (int k = 0; k < 8; k++)
                y[k] = std::inner_product(x.begin(), x.end(), model[k], 0.f);
            float hit = x[88] - x[16], expensive = x[89] - x[17];
            float gain =
                y[0] + .01f * (w[2] * y[1] + w[3] * y[2] - w[4] * y[3] - w[5] * y[4] + w[6] * y[5] +
                               w[7] * y[6] - w[8] * hit - w[9] * expensive - w[10 + i]);
            score[i] = gain;
            if (hit <= .001f * w[12] && gain > top) {
                top = gain;
                best = i + 1;
            }
        }
    }
};
} // namespace mingju::regional::replan
