#pragma once
#include "b15_policy.hpp"
namespace mingju::regional::balance {
inline constexpr Balance aggressive() {
    return {4700, 100, 70, 350, 160, 4908, 6, 6, 0, 0, 0, 0, 6, 0, 0, 6, 0, 0, 0, 0, 0, 106, 100, 100};
}
struct Contrast {
    string first, second;
    PolicyFeatures difference{};
};
Contrast protect(const View &v, bool original = false);
} // namespace mingju::regional::balance
