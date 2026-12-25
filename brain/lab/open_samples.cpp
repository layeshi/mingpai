#include "../src/b15_open.hpp"
#include "b12.hpp"
#include "b14.hpp"
#include "practice.hpp"
#include <fstream>
#include <random>
using namespace mingju;
using namespace mingju::regional;
void sample(int seed, std::ofstream &out) {
    std::mt19937 rng(seed + 7619);
    int seat = seed % 4;
    regional::Table table(true, shuffleWall(108, seed));
    std::array<balance::Open, 2> data;
    while (!table.done()) {
        Replies a;
        for (int s = 0; s < 4; s++) {
            auto v = table.view(s);
            if (s != seat)
                a[s] = choose(v, v.lack[s]).action;
            else if (v.phase == "SWAP" || v.phase == "LACK") {
                bool swap = v.phase == "SWAP";
                a[s] = b12(v).action;
                if (rng() % 100 < (swap ? 60 : 23))
                    a[s] = v.legal[rng() % v.legal.size()];
                data[!swap] = balance::opening(v, a[s]);
            } else
                a[s] = b14(v).action;
        }
        table.advance(a);
    }
    array<float, 8> y{};
    for (auto &t : table.transfers()) {
        if (t.reason == "HU" || t.reason == "ROB" || t.reason == "SELF") {
            if (t.to == seat) {
                y[0] = 1;
                y[1] = t.amount >= 2;
                y[2] = t.amount >= 4;
                y[3] = t.amount >= 8;
                y[4] = t.reason == "SELF";
            }
            if (t.from == seat && t.reason != "SELF")
                y[5] = 1;
        }
        if (t.reason == "GANG")
            y[6] += ((t.to == seat) - (t.from == seat)) * t.amount / 4.f;
    }
    y[7] = table.scores()[seat] / 5.f;
    out.write((const char *)data.data(), sizeof(data));
    out.write((const char *)y.data(), sizeof(y));
}
int main(int argc, char **argv) {
    if (argc != 4)
        return 2;
    std::ofstream out(argv[3], std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    int start = std::stoi(argv[1]), n = std::stoi(argv[2]);
    for (int i = start; i < start + n; i++)
        sample(i, out);
    out.close();
}
