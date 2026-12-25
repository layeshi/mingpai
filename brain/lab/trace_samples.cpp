#include "../src/b15_trace.hpp"
#include "../src/b15_waits.hpp"
#include "b13.hpp"
#include "practice.hpp"
#include <fstream>
#include <random>
using namespace mingju;
using namespace mingju::regional;
void sample(int seed, std::ofstream &out) {
    int seat = seed % 4;
    std::mt19937 rng(seed + 14507);
    regional::Table g(false, shuffleWall(108, seed));
    while (!g.done()) {
        array<View, 4> views;
        Replies r;
        for (int i = 0; i < 4; i++) {
            views[i] = g.view(i);
            r[i] = (i == seat ? b13(views[i]) : choose(views[i], -1)).action;
        }
        auto &v = views[seat];
        if (r[seat].find("PLAY ") == 0 && rng() % 100 < (v.left[0] > 36 ? 30 : 65)) {
            vector<int> legal;
            for (auto &a : v.legal)
                if (a.find("PLAY ") == 0)
                    legal.push_back(parse(a.substr(5)));
            int start = rng() % 3;
            for (int m = 0; m < 2; m++) {
                int t = m == 0 ? parse(r[seat].substr(5)) : legal[rng() % legal.size()];
                int s = (seat + 1 + (start + m) % 3) % 4;
                auto x = trace::encode(v, s, t);
                auto &u = views[s];
                auto mask = waits::State(u.hand, u.packs).masks();
                for (int k = 0; k < 27; k++) {
                    bool possible = u.hand[k] + u.exposed[s][k] < 4;
                    if (!possible) {
                        mask.win &= ~(1u << k);
                        mask.high &= ~(1u << k);
                    }
                    if (seed < 143000000 || (seed >= 143950000 && seed < 144000000) || k == t) {
                        auto h = u.hand;
                        h[k]++;
                        int p = possible ? points(h, u.packs, -1) : 0;
                        if (bool(mask.win & (1u << k)) != (p > 0) ||
                            bool(mask.high & (1u << k)) != (p >= 6))
                            throw std::logic_error("wrong wait mask");
                    }
                }
                int n = 4 - v.hand[t] - v.visible[t], left = n;
                for (int i = 0; i < 4; i++)
                    if (i != seat)
                        left -= views[i].hand[t] - g.revealed(i)[t];
                if (left < 0 || left > n)
                    throw std::logic_error("stock");
                float win = (mask.win >> t) & 1, high = (mask.high >> t) & 1;
                array<float, 8> y{win, high, float(mask.win != 0), float(mask.high != 0),
                                  win, high, u.hand[t] / 3.f,      n ? float(left) / n : 0};
                out.write((const char *)x.data(), sizeof(x));
                out.write((const char *)y.data(), sizeof(y));
            }
        }
        g.advance(r);
    }
}
int main(int argc, char **argv) {
    if (argc != 4)
        return 2;
    int first = std::stoi(argv[1]), n = std::stoi(argv[2]);
    if (first < 142950000 || n < 1 || first > 145000000 - n)
        return 2;
    std::ofstream out(argv[3], std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    for (int i = 0; i < n; i++)
        sample(first + i, out);
    out.close();
}
