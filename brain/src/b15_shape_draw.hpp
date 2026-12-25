#pragma once
#include "../lab/belief/structure.hpp"
namespace mingju::regional::belief {
#include "csStructure.inc"
struct Shaped {
    array<Context, 3> context;
    explicit Shaped(const Board &rows)
        : context{Context(rows[0]), Context(rows[1]), Context(rows[2])} {}
    Deal sample(const Model &model, std::mt19937 &rng, int count, float strength) const {
        return model.allocate(rng, [&](int s, const auto &draw) {
            Cards choice{};
            double best = -1.e30;
            for (int i = 0; i < count; i++) {
                auto h = draw();
                auto x = context[s].encode(h);
                float f = std::inner_product(x.begin(), x.end(), csStructure, 0.f);
                double u = std::max(1.e-15, std::generate_canonical<double, 32>(rng));
                double score = f * strength - std::log(-std::log(u));
                if (score > best) {
                    best = score;
                    choice = h;
                }
            }
            return choice;
        });
    }
};
} // namespace mingju::regional::belief
