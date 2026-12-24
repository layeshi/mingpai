#pragma once
#include "value.hpp"
#include <algorithm>
#include <cmath>
namespace mingju::regional {
using std::array;
using std::size_t;
template <size_t Out, size_t In>
array<float, Out> dense(const array<float, In> &input, const float *&w, bool relu) {
    array<float, Out> result{};
    for (auto x : input) {
        for (size_t j = 0; j < Out; ++j)
            result[j] += x * w[j];
        w += Out;
    }
    for (float &x : result) {
        x += *w++;
        if (relu)
            x = std::max(x, 0.f);
    }
    return result;
}
template <size_t Out, size_t In, size_t N>
array<float, Out> infer(const array<float, In> &input, const float (&weights)[N]) {
    static_assert(N == (In + 1) * 32 + 33 * 16 + 17 * Out);
    auto w = weights;
    auto h = dense<32>(input, w, true);
    auto g = dense<16>(h, w, true);
    auto y = dense<Out>(g, w, false);
    for (size_t i = 0; i < std::min<size_t>(Out, 6); ++i)
        y[i] = 1.f / (1.f + std::exp(-y[i]));
    return y;
}

array<float, 8> changshaParent(const HandInput &);
} // namespace mingju::regional
