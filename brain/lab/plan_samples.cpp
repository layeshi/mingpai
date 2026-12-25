#include "../src/b15_plans.hpp"
#include "b13.hpp"
#include "practice.hpp"
#include <fstream>
#include <random>
using namespace mingju;
using namespace mingju::regional;
void sample(int seed, std::ofstream &out) {
    int seat = seed % 4;
    regional::Table g(false, shuffleWall(108, seed));
    std::mt19937 rng(seed + 18124);
    vector<plans::Features> rows;
    constexpr Style style[] = {{140, 60, 195, 20, 6, -5, -4, 100, 40, 0, 0, 6},
                               {105, 60, 220, 20, 6, 6, -12, 100, 55, 0, 0, 6},
                               {170, 60, 285, 20, 6, -4, -3, 100, 40, 0, 0, 6}};
    int idx = (seed / 4) % 4;
    while (!g.done()) {
        auto v = g.view(seat);
        Replies a;
        for (int s = 0; s < 4; s++) {
            auto w = g.view(s);
            a[s] = s != seat  ? choose(w, -1).action
                   : idx == 3 ? b13(w).action
                              : training::student(w, style[idx], false, 0).action;
        }
        if (a[seat].find("PLAY ") == 0 && v.legal.size() >= 2 && rng() % 10 == 0) {
            auto alt = v.legal[rng() % v.legal.size()];
            if (alt.find("PLAY ") == 0)
                a[seat] = alt;
        }
        g.advance(a);
        if (a[seat].find("PLAY ") != 0)
            continue;
        bool immediate = false;
        for (int s = 0; s < 4; s++)
            if (s != seat && choose(g.view(s), -1).action == "HU")
                immediate = true;
        if (immediate)
            continue;
        int t = parse(a[seat].substr(5));
        auto h = v.hand;
        --h[t];
        rows.push_back(plans::Supply(v).describe(v, h, v.packs));
    }
    array<float, 8> y{};
    for (auto &p : g.transfers())
        if (p.reason != "SHOW") {
            if (p.to == seat) {
                y[0] = 1;
                y[1] = p.amount >= 6;
                y[2] = p.reason == "SELF";
                y[3] = y[1] * y[2];
            }
            if (p.from == seat) {
                y[4] = p.reason != "SELF";
                y[5] = p.reason == "SELF";
                y[6] = (p.amount >= 6 ? 6 : 1) / 6.f;
            }
        }
    y[7] = (y[0] + 5 * y[1] + 2 * y[2] + 10 * y[3]) / 6.f - y[6];
    for (auto &x : rows) {
        out.write((const char *)x.data(), sizeof(x));
        out.write((const char *)y.data(), sizeof(y));
    }
}
int main(int argc, char **argv) {
    if (argc != 4)
        return 2;
    int first = std::stoi(argv[1]), n = std::stoi(argv[2]);
    std::ofstream out(argv[3], std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    for (int i = first; i < first + n; i++)
        sample(i, out);
    out.close();
}
