#include "b13.hpp"
#include "../src/b15_live_wait.hpp"
#include "cs_chance.hpp"
#include "practice.hpp"
#include <fstream>
#include <random>
using namespace mingju;
using namespace mingju::regional;
using namespace mingju::regional::sampled;
Outcome finish(regional::Table g, Replies r, int seat, int discard, Pair &correction) {
    r[seat] = "PLAY " + code(discard);
    g.advance(r);
    while (!g.done()) {
        observe(g, seat, correction);
        r = opponents(g, seat);
        r[seat] = balanceAction(g.view(seat), balance::pursuit::regular).action;
        g.advance(r);
    }
    return utility(g, seat);
}
void sample(int seed, std::ofstream &out) {
    int seat = seed % 4;
    std::mt19937 rng(seed + 483);
    regional::Table g(false, shuffleWall(108, seed));
    while (!g.done()) {
        auto v = g.view(seat);
        auto r = opponents(g, seat);
        auto list = livewait::options(v);
        if (list.size() > 1 && (rng() % 4 || v.left[0] < 8)) {
            auto op = balanceAction(v, balance::pursuit::regular).action;
            if (livewait::prepare(v, op, list)) {
                int mode = rng() % 4, choice = 1;
                float best = -1.e9f;
                for (int i = 1; i < int(list.size()); i++) {
                    auto &a = list[i];
                    if (seed < 133000000) {
                        auto hand = v.hand;
                        --hand[a.t];
                        for (int k = 0; k < 27; k++)
                            if (v.visible[k] + v.hand[k] < 4) {
                                ++hand[k];
                                int q = points(hand, v.packs, -1);
                                --hand[k];
                                if (bool(q) != bool(a.mask.win & (1u << k)) ||
                                    (q == 6) != bool(a.mask.high & (1u << k)))
                                    throw std::logic_error("wait");
                            }
                    }
                    auto &x = a.x;
                    float z = mode == 0   ? float(rng() % 1000)
                              : mode == 1 ? -x[225] - x[226]
                              : mode == 2 ? x[241] + x[253]
                                          : x[243] + 5 * x[255] - x[225] - 5 * x[226];
                    if (z > best) {
                        choice = i;
                        best = z;
                    }
                }
                auto x = livewait::difference(list[0], list[choice]);
                Pair ca{}, cb{};
                auto a = finish(g, r, seat, list[0].t, ca);
                auto b = finish(g, r, seat, list[choice].t, cb);
                for (int i = 0; i < 8; i++) {
                    b[i] -= a[i];
                    for (int j = 0; j < 2; j++)
                        cb[j][i] -= ca[j][i];
                }
                out.write((const char *)x.data(), sizeof(x));
                out.write((const char *)b.data(), sizeof(b));
                for (auto &p : cb)
                    out.write((const char *)p.data(), sizeof(p));
                return;
            }
        }
        r[seat] = b13(v).action;
        g.advance(r);
    }
}
int main(int argc, char **argv) {
    if (argc != 4)
        return 2;
    int first = std::stoi(argv[1]), n = std::stoi(argv[2]);
    if (first < 132900000 || n < 1 || first > 134000000 - n)
        return 2;
    std::ofstream out(argv[3], std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    for (int i = 0; i < n; i++)
        sample(first + i, out);
    out.close();
}
