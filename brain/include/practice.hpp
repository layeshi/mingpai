#pragma once
#include "search.hpp"
namespace mingju {
std::vector<int> shuffleWall(int n, uint32_t seed);
using ChangshaPlayer = mcr::Decision (*)(const mcr::View &);
std::string practice(const std::string &request, const std::string &model = "", int millis = 500,
                     ChangshaPlayer cs2 = nullptr);
} // namespace mingju
