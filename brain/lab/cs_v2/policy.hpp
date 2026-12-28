#pragma once
#include "b15.hpp"

namespace mingju::regional::gold {
// The 24-integer format is shared with the laboratory's grouped scorer.
// This tag is reserved for cs-v2 development arms.
inline bool trial(const Balance &w) { return w.back() == 902; }
std::vector<mcr::string> moves(const mcr::View &, const std::vector<Balance> &);
mcr::Decision play(const mcr::View &);
std::array<float, 8> logits(const std::array<float, 256> &);
} // namespace mingju::regional::gold
