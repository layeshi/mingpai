#include "../src/b15_history.hpp"
#include "b13.hpp"
#include "b14.hpp"
#include "practice.hpp"
#include <fstream>
#include <random>
using namespace mingju;
using namespace mingju::regional;
struct Sample {
    balance::History x;
    array<float, 8> y;
    int s, t, turn;
};
void sample(bool history, bool sc, int seed, std::ofstream &out) {
    std::mt19937 rng(seed + 24673);
    int seat = seed % 4;
    regional::Table g(sc, shuffleWall(108, seed));
    vector<Sample> rows;
    Seats turns{};
    while (!g.done()) {
        array<View, 4> w;
        Replies a;
        for (int s = 0; s < 4; s++) {
            w[s] = g.view(s);
            auto &v = w[s];
            a[s] = s != seat             ? choose(v, v.lack[s]).action
                   : sc && seed % 8 >= 4 ? b14(v).action
                                         : b13(v).action;
            if (s != seat && a[s].find("PLAY ") == 0) {
                int t = parse(a[s].substr(5));
                for (auto &r : rows)
                    if (r.s == s && r.t == t && turns[s] - r.turn < 5)
                        r.y[5] = 1;
                ++turns[s];
            }
        }
        auto &v = w[seat];
        if (a[seat].find("PLAY ") == 0) {
            int tiles[27], n = 0;
            for (int t = 0; t < 27; t++)
                if (v.hand[t])
                    tiles[n++] = t;
            for (int s = 0; s < 4; s++)
                if (s != seat && !v.retired[s]) {
                    auto h = w[s].hand;
                    bool forced = false;
                    for (int k = 0; k < 27; k++)
                        if (h[k] && k / 9 == v.lack[s])
                            forced = true;
                    for (int i = 0; i < 2; i++) {
                        int t = i == 0 || rng() % 2 ? tiles[rng() % n] : rng() % 27;
                        if (h[t] == 4 || (history && v.lack[s] == t / 9))
                            continue;
                        int pool = 4 - v.hand[t] - v.visible[t], stock = pool;
                        for (int j = 0; j < 4; j++)
                            if (j != seat)
                                stock -= w[j].hand[t] - g.revealed(j)[t];
                        int num = h[t]++;
                        int fan = points(h, w[s].packs, v.lack[s]);
                        h[t]--;
                        bool call = !fan && !forced && v.lack[s] != t / 9 && v.left[0] > 0;
                        rows.push_back(
                            {balance::observations(v, s, t),
                             {float(fan > 0), float(fan >= 2), float(sc && fan >= 4),
                              float(call && num == 3), float(call && num == 2 && (sc || t % 3 != 1)), 0,
                              float(num) / 3.f, pool ? float(stock) / pool : 0},
                             s,
                             t,
                             turns[s]});
                    }
                }
        }
        g.advance(a);
    }
    for (auto &r : rows) {
        out.write((const char *)r.x.data(), history ? sizeof(r.x) : sizeof(balance::Risk));
        out.write((const char *)r.y.data(), sizeof(r.y));
    }
}
int main(int argc, char **argv) {
    bool history = argc == 6 && string(argv[1]) == "history";
    if (history)
        ++argv;
    else if (argc != 5)
        return 2;
    std::ofstream out(argv[4], std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    int first = std::stoi(argv[2]), n = std::stoi(argv[3]);
    for (int i = first; i < first + n; i++)
        sample(history, string(argv[1]) == "sc", i, out);
    out.close();
}
