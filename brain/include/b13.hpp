#pragma once
#include "value.hpp"

namespace mingju::regional {
// Frozen from evidence/b13/selection/styles.json. SWAP and LACK keep the B12 opening.
inline mcr::Decision b13(const mcr::View &v) {
    constexpr Style cs{140, 70, 235, 20, 10, -7, -4, 0, 0, 5, 18, 2};
    constexpr Style sc{350, 10, 280, 5, 7, 13, 0, 12, 46, 20, 13, 38};
    return valueAction(v, v.lack.at(v.seat) < 0 ? cs : sc);
}
} // namespace mingju::regional
