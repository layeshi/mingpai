#pragma once
#include "mcr.hpp"
namespace mingju {
// -1 for Changsha, 0..2 for Sichuan after declaring a missing suit.
mcr::Decision attack(const mcr::View &view, bool standard, int missing);
} // namespace mingju
