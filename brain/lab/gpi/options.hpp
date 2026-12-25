#pragma once
#include "../actor/returns.hpp"
#include "../switching/switch.hpp"
namespace mingju::regional::gpi {
inline string policy(const View &v, int k) {
    if (k == 2)
        return actor::historical(v, 3);
    if (k == 0 || k == 1)
        return switching::policy(v, k == 1);
    throw std::logic_error("unknown policy");
}
using Input = array<array<float, 256>, 3>;
struct Choices {
    array<string, 3> action;
    array<int, 3> key{0, 1, 2};
    explicit Choices(const View &v) {
        for (int k = 0; k < 3; k++) {
            action[k] = policy(v, k);
            for (int j = 0; j < k; j++)
                if (action[j] == action[k]) {
                    key[k] = j;
                    break;
                }
        }
    }
    bool differs() const { return key[1] || key[2]; }
    Input encode(const View &v) const {
        auto rows = actor::Observation(v).choices();
        Input x{};
        for (int i = 0; i < 3; i++) {
            if (key[i] != i) {
                x[i] = x[key[i]];
                continue;
            }
            auto &row = rows.at(actor::indexOf(v, action[i]));
            auto &a = x[i];
            std::copy(row.begin(), row.end(), a.begin());
            int j = 224;
            for (int version : {794, 805, 810})
                for (float z : transition::estimate(row, version))
                    a.at(j++) = z;
            for (float z : actor::forward(row, 785))
                a.at(j++) = z;
            if (j != 256)
                throw std::logic_error("input size");
        }
        return x;
    }
};
} // namespace mingju::regional::gpi
