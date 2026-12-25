#pragma once
#include "mcr.hpp"
namespace mingju::regional {
using Balance = std::array<int, 24>;
std::vector<mcr::string> balanceMoves(const mcr::View &, const std::vector<Balance> &);
mcr::Decision balanceAction(const mcr::View &, const Balance &);
} // namespace mingju::regional
