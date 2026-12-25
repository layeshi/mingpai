#pragma once
#include "b15.hpp"
#include <stdexcept>

namespace mingju::regional {
// Accepted on sc-v1. See evidence/b15/sc-validation-03/freeze.json.
inline constexpr Balance sichuanB15{4700, 100, 70, 350, 160, 5402, 1, 150, 290, 630, 30, 0,
                                    0, 100, 0, 85, 0, 150, 20, 0, 25, 106, 55, 75};
inline mcr::Decision b15Sichuan(const mcr::View &v) {
    if (v.phase != "SWAP" && v.phase != "LACK" && v.lack.at(v.seat) < 0)
        throw std::invalid_argument("B15 requires sc-v1");
    return balanceAction(v, sichuanB15);
}
} // namespace mingju::regional
