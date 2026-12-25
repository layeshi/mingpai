#include "../src/b15_horizon.hpp"
#include "cs_chance.hpp"
#include "practice.hpp"
#include <fstream>
#include <random>
using namespace mingju;
using namespace mingju::regional;
using namespace mingju::regional::sampled;
struct Sample {
    horizon::Input features;
    Outcome before;
};
void collect(int seed, std::ofstream &out) {
    int seat = seed % 4;
    regional::Table table(false, shuffleWall(108, seed));
    vector<Sample> rows;
    Pair changes{};
    std::mt19937 rng(seed + 4188);
    while (!table.done()) {
        observe(table, seat, changes);
        auto v = table.view(seat);
        auto r = opponents(table, seat);
        r[seat] = balanceAction(v, horizon::parent).action;
        if (r[seat].find("PLAY ") != 0) {
            table.advance(r);
            continue;
        }
        if (v.legal.size() > 1 && rng() % 100 < 9) {
            auto alternative = v.legal[rng() % v.legal.size()];
            if (alternative.find("PLAY ") == 0)
                r[seat] = alternative;
        }
        table.advance(r);
        bool immediate = false;
        for (int i = 0; i < 4; i++)
            if (i != seat && table.view(i).fan.total)
                immediate = true;
        if (immediate)
            continue;
        int t = parse(r[seat].substr(5));
        auto h = v.hand;
        --h[t];
        auto x = horizon::encode(v, h, v.packs, plans::Supply(v));
        rows.push_back({x, changes[0]});
    }
    auto y = utility(table, seat);
    for (auto &s : rows) {
        Outcome label{y[1] - y[2] - y[5] + y[6], y[2] - y[6], y[5] - y[6], y[6], y[3], y[7],
                      std::max(0.f, -y[0]) / 6,  y[0] / 6};
        auto d = changes[0];
        for (int i = 0; i < 8; i++)
            d[i] -= s.before[i];
        array<float, 5> correction{d[5] - d[6], d[6], d[7], (3 * d[5] + 15 * d[6] - d[0]) / 6,
                                   d[0] / 6};
        out.write((const char *)s.features.data(), sizeof(s.features));
        out.write((const char *)label.data(), sizeof(label));
        out.write((const char *)correction.data(), sizeof(correction));
    }
}
int main(int argc, char **argv) {
    if (argc != 4)
        return 2;
    int first = std::stoi(argv[1]), n = std::stoi(argv[2]);
    if (first < 135950000 || n < 1 || first > 137000000 - n)
        return 2;
    std::ofstream out(argv[3], std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    for (int i = 0; i < n; i++)
        collect(first + i, out);
    out.close();
}
