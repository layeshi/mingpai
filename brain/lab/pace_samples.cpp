#include "../src/b15_pace.hpp"
#include "b13.hpp"
#include "cs_outcome.hpp"
#include "practice.hpp"
#include <fstream>
#include <random>
using namespace mingju;
using namespace mingju::regional;
using namespace mingju::regional::sampled;
Outcome continuation(regional::Table t, int seat, Replies actions) {
    auto start = t.view(seat);
    if (start.actor != seat)
        actions[seat] = "PASS";
    int turns = 0, discards = 0;
    t.advance(actions);
    while (!t.done()) {
        auto v = t.view(seat);
        auto r = opponents(t, seat);
        if (v.actor == seat && v.phase == "DRAW") {
            ++turns;
            r[seat] = "PLAY " + code(v.tile);
        } else
            r[seat] = "PASS";
        if (v.phase == "PLAY")
            ++discards;
        t.advance(r);
    }
    if (turns > start.left[0])
        throw std::logic_error("extra draw");
    bool big = false;
    for (auto &p : t.transfers())
        if (p.reason != "SHOW") {
            if (p.to == seat)
                throw std::logic_error("passive win");
            big |= p.amount >= 6;
        }
    return {float(turns >= 1), float(turns >= 2), float(turns >= 4), float(turns >= 6),
            float(turns >= 9), float(big),        turns / 14.f,      discards / 54.f};
}
void sample(int seed, std::ofstream &out) {
    int seat = seed % 4;
    regional::Table g(false, shuffleWall(108, seed));
    std::mt19937 rng(seed + 2309);
    int count = 0;
    while (!g.done() && count < 3) {
        auto v = g.view(seat);
        auto r = opponents(g, seat);
        r[seat] = b13(v).action;
        if (pace::eligible(v) && (v.actor != seat || r[seat].find("PLAY ") == 0) &&
            (rng() % 100 < (v.left[0] <= 20 ? 55 : 18))) {
            auto x = pace::encode(v);
            auto y = continuation(g, seat, r);
            out.write((const char *)x.data(), sizeof(x));
            out.write((const char *)y.data(), sizeof(y));
            count++;
        }
        g.advance(r);
    }
}
int main(int argc, char **argv) {
    if (argc != 4)
        return 2;
    int first = std::stoi(argv[1]), n = std::stoi(argv[2]);
    if (first < 137950000 || n < 1 || first > 139000000 - n)
        return 2;
    std::ofstream out(argv[3], std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    for (int i = 0; i < n; i++)
        sample(first + i, out);
    out.close();
}
