#pragma once
#include "mcr.hpp"
namespace mingju {
// -1 for Changsha, 0..2 for Sichuan after declaring a missing suit.
mcr::Decision attack(const mcr::View &view, bool standard, int missing, bool defend = false);
// Relative exposure units, not a probability of winning or dealing in.
int exposure(const mcr::View &, int opponent, int tile, bool standard);
} // namespace mingju
