#pragma once
#include "mcr.hpp"
namespace mingju::regional::balance {
struct Choice {
    mcr::string action;
    int discard;
    std::array<float, 256> x;
    float prior;
    mcr::Counts hand;
    std::vector<mcr::Pack> packs;
};
std::vector<Choice> shortlist(const mcr::View &, int width, unsigned sample = 0, int fast = 0);
} // namespace mingju::regional::balance
