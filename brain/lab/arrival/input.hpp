#pragma once
#include "../../src/b15_mates.hpp"
#include "../../src/b15_joint_score.hpp"
namespace mingju::regional::arrival {
using Input = array<float, 224>;
struct Inputs {
    const View &v;
    mates::State state;
    explicit Inputs(const View &v) : v(v), state(v) {}
    Input encode(int t, int discarded, const array<float, 8> &risk) const {
        Input x{};
        auto m = balance::availability(v, t);
        std::copy(m.begin(), m.end(), x.begin());
        int pos = 192;
        for (float z : state.future)
            x.at(pos++) = z;
        for (float z : risk)
            x.at(pos++) = z;
        auto &q = state.pool;
        for (float z : {q.draw[t], q.give[t], q.fast[t], q.chi[t], q.risk[t], q.n[t] / 4.f,
                        q.draw[discarded], q.give[discarded], q.risk[discarded], float(t == discarded),
                        float(t / 9 == discarded / 9), float(t % 3 == 1), float(t % 9),
                        float(v.seat == 0), float(v.phase == "DISCARD"), v.left[0] / 54.f})
            x.at(pos++) = z;
        if (pos != 224)
            throw std::logic_error("width");
        return x;
    }
};
} // namespace mingju::regional::arrival
