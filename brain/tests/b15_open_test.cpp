#include "../src/b15_incoming.hpp"
#include "regional.hpp"
#include "practice.hpp"
#include <chrono>
#include <iostream>
#include <numeric>
using namespace mingju;
using namespace mingju::regional;
void require(bool ok) {
    if (!ok)
        throw std::logic_error("exchange sampling check failed");
}
int main() {
    long long peak = 0;
    for (int i = 0; i < 100; i++) {
        auto wall = shuffleWall(108, 4200 + i);
        auto v = regional::Table(true, wall).view(0);
        auto expected = choose(v, -1).action;
        auto gift = exchange::simulateGift(v.hand);
        std::sort(gift.begin(), gift.end());
        for (int j = 0; j < 3; j++)
            require(gift[j] == parse(expected.substr(5 + 3 * j, 2)));
        std::reverse(wall.begin(), wall.end() - 13);
        auto w = regional::Table(true, wall).view(0);
        auto sample = exchange::distribution(v, 48);
        require(sample == exchange::distribution(w, 48));
        for (auto r : sample) {
            auto hand = v.hand;
            for (int t : r) {
                require(t / 9 == r[0] / 9);
                require(++hand[t] <= 4);
            }
        }
        for (int code : {4000, 4100, 4700, 5100}) {
            Balance variant{code, 100, 70, 350, 160};
            auto op = balanceAction(v, variant).action;
            require(op == balanceAction(w, variant).action);
            require(std::find(v.legal.begin(), v.legal.end(), op) != v.legal.end());
            if (code == 4000) {
                variant[0] = 100;
                require(op == balanceAction(v, variant).action);
            }
        }
        Balance params{2050, 100, 70, 350, 160};
        auto start = Clock::now();
        auto a = balanceAction(v, params);
        auto us = std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - start).count();
        peak = std::max<long long>(peak, us);
        require(a.action == balanceAction(w, params).action);
        require(std::find(v.legal.begin(), v.legal.end(), a.action) != v.legal.end());
    }
    require(peak < 500000);
    std::cout << "100 exchange snapshots, 4800 hypothetical gifts, peak " << peak << " us\n";
}
