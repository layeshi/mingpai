#pragma once
#include "b12.hpp"
#include "b13.hpp"
#include "b14.hpp"
#include "b15.hpp"
#include "regional.hpp"
namespace mingju::regional::actor {
constexpr Balance classic{6, 3, 100, 600, 0, 0, 100, 0, 0, 0, 0, 0,
                          0, 0, 0,   0,   0, 0, 0,   0, 0, 0, 0, 691};
constexpr Balance routes{6,  1, 168, 274, 458, 38, -3, 107, -6, 117, -4, 10,
                         12, 0, 0,   0,   0,   0,  0,  0,   0,  0,   0,  762};
inline string historical(const View &v, int model) {
    if (v.legal.size() == 1)
        return v.legal.front();
    switch (model) {
    case 0:
        return choose(v, -1).action;
    case 1:
        return b12(v).action;
    case 2:
        return b13(v).action;
    case 3:
        return b14(v).action;
    case 4:
        return balanceAction(v, classic).action;
    case 5:
        return balanceAction(v, routes).action;
    }
    throw std::logic_error("invalid teacher");
}
} // namespace mingju::regional::actor
