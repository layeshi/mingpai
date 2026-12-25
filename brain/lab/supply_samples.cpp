#include "b13.hpp"
#include "../src/b15_supply.hpp"
#include "practice.hpp"
#include "forecast.hpp"
#include "regional.hpp"
#include <fstream>
#include <random>
#include <stdexcept>

using namespace mingju;
using namespace mingju::regional;
struct Trace {
    balance::Availability x;
    array<float, 8> labels;
    int step, t;
};
void sample(int seed, std::ofstream &out) {
    std::mt19937 rng(seed + 39);
    int seat = seed % 4;
    regional::Table g(false, shuffleWall(108, seed));
    vector<Trace> data;
    int turn = 0;
    while (!g.done()) {
        auto v = g.view(seat);
        Replies a;
        array<View, 4> obs;
        for (int s = 0; s < 4; s++) {
            obs[s] = g.view(s);
            a[s] = s == seat ? b13(v).action : choose(obs[s], -1).action;
            if (s != seat && a[s].find("PLAY ") == 0) {
                int t = parse(a[s].substr(5));
                for (auto &tr : data)
                    if (tr.t == t && turn - tr.step < 14) {
                        tr.labels[1] = 1;
                        if (turn - tr.step < 2)
                            tr.labels[6] = 1;
                        if (turn - tr.step < 5) {
                            tr.labels[2] = 1;
                            if ((s + 1) % 4 == seat)
                                tr.labels[7] = 1;
                        }
                        if ((s + 1) % 4 == seat)
                            tr.labels[3] = 1;
                    }
                ++turn;
            }
        }
        if (a[seat].find("PLAY ") == 0) {
            for (int t = 0; t < 27; ++t) {
                int n = 4 - v.visible[t] - v.hand[t];
                if (n == 0 || rng() % 6 != 0)
                    continue;
                // Private state contributes labels only. Remaining tiles include birds.
                int stock = 4;
                bool hu = false, high = false;
                for (int s = 0; s < 4; s++) {
                    stock -= obs[s].hand[t];
                    if (s != seat && obs[s].hand[t] < 4) {
                        auto ph = obs[s].hand;
                        ++ph[t];
                        int pay = points(ph, obs[s].packs, -1);
                        high |= pay == 6;
                        hu |= pay > 0;
                    }
                }
                stock -= v.visible[t];
                for (int s = 0; s < 4; s++)
                    if (s != seat)
                        stock += g.revealed(s)[t];
                if (stock < 0 || stock > n)
                    throw std::runtime_error("invalid counter");
                data.push_back({balance::availability(v, t),
                                {float(stock) / n, 0, 0, 0, float(hu), float(high)},
                                turn,
                                t});
            }
        }
        g.advance(a);
    }
    for (auto &q : data) {
        out.write(reinterpret_cast<const char *>(q.x.data()), sizeof(q.x));
        out.write(reinterpret_cast<const char *>(q.labels.data()), sizeof(q.labels));
    }
}
int main(int argc, char **argv) {
    if (argc != 4)
        return 2;
    int first = std::stoi(argv[1]), count = std::stoi(argv[2]);
    if (first < 0 || first > 179000000 || count < 1 || count > 1000000)
        return 2;
    std::ofstream out(argv[3], std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    for (int seed = first; seed < first + count; seed++)
        sample(seed, out);
}
