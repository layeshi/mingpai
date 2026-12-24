#pragma once
#include "mcr.hpp"
namespace mingju::regional {
using OpenInput = std::array<float, 96>;
OpenInput probabilityInput(const mcr::View &, int tile);
using ForecastInput = std::array<float, 64>;
ForecastInput forecastInput(const mcr::View &, int opponent, int tile);
} // namespace mingju::regional
