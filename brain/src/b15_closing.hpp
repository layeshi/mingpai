#pragma once
#include "b15_policy.hpp"
namespace mingju::regional::balance {
inline constexpr Balance closingBase() {
    Balance w{4700, 100, 70, 350, 160, 4908};
    w[22] = 100;
    return w;
}
inline bool closing(const View &v) {
    return v.left[0] <= 20 && v.phase != "SWAP" && v.phase != "LACK" && branch(v);
}
vector<Proposal> choicesAtEnd(const View &v);
} // namespace mingju::regional::balance
