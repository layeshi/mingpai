#pragma once
#include "value.hpp"

namespace mingju::regional {
mcr::Decision b14(const mcr::View &);
mcr::Decision routeAction(const mcr::View &, const Style &);
namespace training {
struct Candidate {
    mcr::string action;
    std::array<float, 256> x;
    int discard;
    float score;
};
std::vector<Candidate> alternatives(const mcr::View &);
using Ahead = std::array<float, 160>;
Ahead features(const mcr::View &, const mcr::Counts &, const std::vector<mcr::Pack> &);
mcr::Decision student(const mcr::View &, const Style &, bool refine, unsigned draw);
} // namespace training
using RouteInput = std::array<float, 96>;
RouteInput routeInput(const mcr::View &, const mcr::Counts &, const std::vector<mcr::Pack> &);
} // namespace mingju::regional
