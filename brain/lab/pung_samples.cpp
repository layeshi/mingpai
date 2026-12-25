#include "../src/b15_pungs.hpp"
#include "b13.hpp"
#include "practice.hpp"
#include "cs_outcome.hpp"
#include <fstream>
#include <random>
using namespace mingju;
using namespace mingju::regional;
using namespace mingju::regional::sampled;
string choosePung(const View &v) {
    if (v.legal.size() == 1)
        return v.legal.front();
    if (v.fan.total >= 6 && std::find(v.legal.begin(), v.legal.end(), "HU") != v.legal.end())
        return "HU";
    if (v.seat != v.actor) {
        if (v.hand.at(v.tile) == 2 &&
            std::find(v.legal.begin(), v.legal.end(), "PENG") != v.legal.end())
            return "PENG";
        return "PASS";
    }
    string pick;
    float best = 1.e9;
    for (auto &op : v.legal)
        if (op.find("PLAY ") == 0) {
            int t = parse(op.substr(5));
            int n = 4 - v.hand[t] - v.visible[t];
            auto y = infer<6>(probabilityInput(v, t), plans::supplyWeights);
            float keep = v.hand[t] == 4   ? 0.f
                         : v.hand[t] == 3 ? 12.f
                         : v.hand[t] == 2 ? 3.3f + .5f * n
                                          : .28f * n + .12f * n * y[0] + .15f * y[1];
            float cost = keep + 4 * y[4] + 10 * y[5];
            if (cost < best) {
                pick = op;
                best = cost;
            }
        }
    if (pick.empty())
        throw std::logic_error("no discard");
    return pick;
}
Outcome follow(regional::Table g, int seat, Replies r, const string &first) {
    r[seat] = first;
    g.advance(r);
    bool ordinary = false, pung = false;
    while (!g.done()) {
        auto v = g.view(seat);
        auto a = opponents(g, seat);
        a[seat] = choosePung(v);
        if (v.fan.total == 1)
            ordinary = true;
        if (a[seat] == "HU") {
            auto h = v.hand;
            if (v.actor != seat)
                ++h[v.tile];
            int eyes = 0;
            for (int t = 0; t < 27; t++) {
                if (h[t] == 2)
                    ++eyes;
                else if (h[t] && h[t] != 3)
                    eyes += 10;
            }
            pung = eyes == 1 && pungs::possible(v);
        }
        g.advance(a);
    }
    auto y = utility(g, seat);
    if (y[1] != y[2])
        throw std::logic_error("unexpected ordinary win");
    return {pung * y[1],      pung * y[5], float(ordinary), y[3],
            float(y[4] >= 6), y[7],        y[0] / 6,        y[4] / 6};
}
void sample(int seed, std::ofstream &out) {
    int seat = seed % 4, used = 0;
    std::mt19937 rng(seed + 48521);
    regional::Table g(false, shuffleWall(108, seed));
    while (!g.done() && used < 2) {
        auto v = g.view(seat);
        auto r = opponents(g, seat);
        r[seat] = b13(v).action;
        if (!pungs::possible(v))
            return;
        bool own = r[seat].find("PLAY ") == 0;
        if (v.legal.size() > 1 && v.left[0] > 0 && v.fan.total <= 0 &&
            (own || (v.phase == "PLAY" && v.actor != seat)) && rng() % 100 < (own ? 21 : 38)) {
            string chosen = "PASS";
            int t = -1;
            if (own) {
                int mode = rng() % 4;
                chosen = mode == 0   ? choosePung(v)
                         : mode == 1 ? v.legal[rng() % v.legal.size()]
                                     : r[seat];
                if (chosen.find("PLAY ") != 0)
                    chosen = r[seat];
                t = parse(chosen.substr(5));
            }
            auto x = pungs::encode(v, t, mates::State(v));
            auto y = follow(g, seat, r, chosen);
            out.write((const char *)x.data(), sizeof(x));
            out.write((const char *)y.data(), sizeof(y));
            ++used;
        }
        g.advance(r);
    }
}
int main(int argc, char **argv) {
    if (argc != 4)
        return 2;
    int first = std::stoi(argv[1]), n = std::stoi(argv[2]);
    if (first < 144950000 || n < 1 || first > 146000000 - n)
        return 2;
    std::ofstream out(argv[3], std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    for (int i = 0; i < n; i++)
        sample(first + i, out);
    out.close();
}
