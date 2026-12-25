#pragma once
#include "b15_risk.hpp"
namespace mingju::regional::balance {
using Availability = std::array<float, 192>;
inline Availability availability(const View &v, int tile) {
    Availability ans{};
    auto core = probabilityInput(v, tile);
    std::copy(core.begin(), core.end(), ans.begin());
    int pos = 96;
    auto emit = [&](float value) { ans.at(pos++) = value; };
    for (int j = 1; j <= 3; j++) {
        int s = (v.seat + j) % 4;
        // A discard after this rival's last play gives evidence about
        // both accepting the tile and having a pair of it. Keep earlier
        // opportunities distinct from the most recent one.
        int latest = -1, prior = -1, later = 0, rel = 0, higher = 0, lower = 0;
        int age = 50, passed = 50, offered = 0, taken = 0, neighbors = 0, edges = 0;
        int low = 0, high = 0, duplicates = 0, nearby = 0;
        for (int i = v.river.size - 1; i >= 0; i--) {
            int a = v.river.tile[i] / 27, k = v.river.tile[i] % 27;
            if (a != s) {
                if (k == tile) {
                    passed = std::min(passed, later);
                    offered += later <= 2;
                }
                if (k / 9 == tile / 9 && std::abs(k - tile) <= 2 && later <= 2)
                    ++neighbors;
                continue;
            }
            if (latest < 0)
                latest = k;
            else if (prior < 0)
                prior = k;
            if (k == tile)
                age = std::min(age, later);
            if (k / 9 == tile / 9) {
                rel += later < 4;
                low += k < tile;
                high += k > tile;
                nearby += later < 4 && std::abs(k - tile) <= 2;
            }
            duplicates += v.discarded[s][k] > 1;
            edges += k % 9 == 0 || k % 9 == 8;
            higher += k > tile && later < 4;
            lower += k < tile && later < 4;
            ++later;
        }
        for (int k = 0; k < 27; k++)
            taken += v.exposed[s][k];
        for (int k : {latest, prior}) {
            emit(k < 0);
            emit(k < 0 ? 0 : k / 26.f);
            emit(k >= 0 && k / 9 == tile / 9);
            emit(k > tile);
            emit(k >= 0 && k < tile);
            emit(k == tile);
        }
        for (float z : {later / 16.f,       rel / 4.f,          higher / 4.f,      lower / 4.f,
                        age / 50.f,         passed / 50.f,      float(age == 0),   float(passed == 0),
                        float(passed <= 2), float(passed < 50), offered / 3.f,     taken / 12.f,
                        neighbors / 5.f,    edges / 6.f,        low / 6.f,         high / 6.f,
                        duplicates / 6.f,   nearby / 4.f,       float(taken >= 9), float(taken == 0)})
            emit(z);
    }
    return ans;
}
} // namespace mingju::regional::balance
