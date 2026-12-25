#pragma once
#include "b15_expert_rank.hpp"
namespace mingju::regional::balance::pursuit {
inline constexpr Balance regular{6,  100, 169,  134, 307, 54,  5,   226, 56, 60,  251, 310,
                                 36, 47,  -198, 86,  54,  225, 371, 27,  78, 109, 25,  541};
inline constexpr Balance ambitious{6, 100, 35, 430, 190, 20, 25, 225, 20, 0, 0, 0,
                                   0, 0,   0,  0,   0,   0,  0,  0,   0,  0, 0, 431};
using Input = experts::Input;
struct Choice {
    string regularMove, extraMove;
    Input x{};
};
inline Choice assess(const View &v) {
    vector<Input> selected(2);
    auto ops = experts::rank(v, {regular, ambitious}, nullptr, &selected);
    Choice c{ops[0], ops[1]};
    if (ops[0] == ops[1])
        return c;
    auto &a = selected[0];
    auto &b = selected[1];
    array<float, 32> terms{};
    for (int j = 0; j < 8; j++)
        for (int i = 0; i < 256; i++)
            terms[j] += (a[i] - b[i]) * experts::csExperts[0][j][i];
    int n = 8;
    for (int k :
         {0, 4, 5, 6, 7, 8, 10, 27, 28, 29, 30, 31, 35, 36, 43, 59, 60, 73, 74, 75, 76, 88, 89, 161})
        terms.at(n++) = a[k] - b[k];
    // Context is visible before choosing between the two actions.
    n = 0;
    for (float f : {1.f, a[43], std::clamp(5 * b[28], 0.f, 1.f), a[27], b[27], a[59],
                    std::clamp(8 * std::max(a[4], b[4]), 0.f, 1.f), float(v.actor != v.seat)})
        for (float t : terms)
            c.x.at(n++) = f * t;
    c.x[22] = 1;
    return c;
}
} // namespace mingju::regional::balance::pursuit
