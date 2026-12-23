#pragma once
#include "learnt.hpp"

namespace mingju::regional {
// Frozen from evidence/b12/training/weights.json. Both policies use the same
// feature order, with the five exchange/declaration weights unused in cs-v1.
inline mcr::Decision b12(const mcr::View &view) {
    constexpr Weights cs{160, 75, 307, 10, 30, -27, 16, -2, 0, 0, 0, 0, 0};
    constexpr Weights sc{345, 74, 154, 14, 40, 109, 39, 226, 26, 28, 147, 11, 19};
    bool sichuan = view.phase == "SWAP" || view.phase == "LACK" || view.lack.at(view.seat) >= 0;
    return rankAction(view, sichuan ? sc : cs);
}
} // namespace mingju::regional
