#pragma once
#include "mcr.hpp"

namespace mingju::regional {
using HandInput = std::array<float, 48>;
using RiskInput = std::array<float, 24>;
// Hand is the standing hand AFTER discarding or passing. Public availability
// always comes from the original observation, before any hypothetical claims.
HandInput handInput(const mcr::View &, mcr::Counts, const std::vector<mcr::Pack> &);
RiskInput riskInput(const mcr::View &, int opponent, int tile);
using Style = std::array<int, 12>;
struct ValueModel {
    float hand[49 * 32 + 33 * 16 + 17 * 8];
    float risk[25 * 32 + 33 * 16 + 17 * 4];
};
mcr::Decision valueAction(const mcr::View &, const Style &);
mcr::Decision valueAction(const mcr::View &, const Style &, const ValueModel &);
} // namespace mingju::regional
