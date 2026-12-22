#pragma once
#include "network.hpp"
#include <atomic>
namespace mingju::mcr {
// Session-local shrinkage towards a neutral 1/4 win share.
class Behavior {
    Seats wins{}, games{};

  public:
    void record(int s, bool won) {
        games.at(s)++;
        wins.at(s) += won;
    }
    double prior(int s) const { return .2 * (wins.at(s) - .25 * games.at(s)) / (games.at(s) + 20.); }
    void clear() {
        wins = {};
        games = {};
    }
};
struct Risk {
    double ready, threat, dealIn, loss;
};
Risk estimate(const View &, int opponent, int tile, double prior = 0);
Decision search(const View &, int policy, uint32_t seed, Clock::time_point until,
                const std::atomic<bool> *cancel = nullptr);
} // namespace mingju::mcr
