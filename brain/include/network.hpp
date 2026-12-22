#pragma once
#include "mcr.hpp"
#include <chrono>

namespace mingju::mcr {
using Clock = std::chrono::steady_clock;
struct Network {
    struct Layer {
        int width, rows;
        vector<float> weights, bias;
        vector<float> forward(const vector<float> &input, bool conv) const;
    };
    vector<Layer> layers;
    explicit Network(const string &path);
    vector<float> logits(vector<float> input, Clock::time_point until = Clock::time_point::max()) const;
};
int actionId(const View &, const string &);
vector<float> features(const View &);
Decision predict(const View &, const vector<Network> &,
                 Clock::time_point until = Clock::time_point::max());
} // namespace mingju::mcr
