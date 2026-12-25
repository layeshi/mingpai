#pragma once
#include "../../src/b15_actor.hpp"
#include "pool.hpp"
#include <fstream>
#include <random>
namespace mingju::regional::actor {
struct Record {
    actor::Features x;
    array<float, 12> meta;
};
using Network = float[(224 + 1) * 80 + 81 * 40 + 41 * 8];
struct Player {
    Network params{};
    explicit Player(const string &path) {
        std::ifstream in(path, std::ios::binary);
        if (!in.read((char *)params, sizeof(params)) || in.peek() != EOF)
            throw std::logic_error("invalid policy file");
        for (float f : params)
            if (!std::isfinite(f))
                throw std::logic_error("nonfinite parameters");
    }
    string decide(const View &v, std::mt19937 &rng, vector<Record> *data, int group, int model,
                  int seed) const {
        if (v.legal.size() == 1)
            return v.legal.front();
        auto batch = actor::Observation(v).choices();
        vector<double> weights;
        for (auto &x : batch) {
            auto y = balance::utility<224>(x, params);
            if (!std::isfinite(y[0]))
                throw std::logic_error("policy logit");
            weights.push_back(y[0]);
        }
        double top = *std::max_element(weights.begin(), weights.end());
        for (double &q : weights)
            q = std::exp(q - top);
        double total = std::accumulate(weights.begin(), weights.end(), 0.);
        std::discrete_distribution<int> draw(weights.begin(), weights.end());
        size_t chosen = draw(rng);
        if (data) {
            for (size_t i = 0; i < batch.size(); i++) {
                data->push_back({batch[i],
                                 {float(seed - 149000000), float(v.seat), float(group),
                                  float(batch.size()), float(i), float(actor::kind(v.legal[i])),
                                  float(i == chosen), float(v.left[0]), float(weights[i] / total),
                                  float(model), float(v.fan.total), float(v.phase == "DISCARD")}});
            }
        }
        return v.legal.at(chosen);
    }
};
} // namespace mingju::regional::actor
