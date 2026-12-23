#pragma once
#include "mcr.hpp"

namespace mingju::regional {
// B12. Integer weights for ranking legal actions, not probabilities.
struct Weights {
    int flush, pairs, pungs, outs, risk, claim, keepPair, keepTriplet;
    int shortSuit, openingPair, openingTriplet, openingLink, gift;
};
mcr::Decision rankAction(const mcr::View &, const Weights &);
} // namespace mingju::regional
