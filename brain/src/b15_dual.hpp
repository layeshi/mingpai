#pragma once
#include "value_net.hpp"
namespace mingju::regional::balance {
template <size_t Width, size_t N, size_t Count>
std::array<float, 8> utility(const std::array<float, N> &x, const float (&coef)[Count]) {
    static_assert(N >= Width && Count == (Width + 1) * 80 + 81 * 40 + 41 * 8);
    std::array<float, Width> input{};
    std::copy_n(x.begin(), Width, input.begin());
    auto w = coef;
    auto h = dense<80>(input, w, true);
    auto g = dense<40>(h, w, true);
    return dense<8>(g, w, false);
}
} // namespace mingju::regional::balance
