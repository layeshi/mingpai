#include "../src/b15_diverse.hpp"
#include "cs_chance.hpp"
#include "practice.hpp"
#include <fstream>
#include <random>
using namespace mingju;
using namespace mingju::regional;
using namespace mingju::regional::sampled;
using namespace mingju::regional::balance;
struct Trial {
    experts::Input x, z;
    Outcome alt;
    Pair correction;
};
Outcome finish(regional::Table g, Replies r, int seat, const string &op, Pair &adjustment) {
    r[seat] = op;
    g.advance(r);
    while (!g.done()) {
        observe(g, seat, adjustment);
        r = opponents(g, seat);
        r[seat] = balanceAction(g.view(seat), pursuit::regular).action;
        g.advance(r);
    }
    return sampled::utility(g, seat);
}
void sample(int seed, std::ofstream &out) {
    int seat = seed % 4;
    std::mt19937 rng(seed + 1572);
    regional::Table g(false, shuffleWall(108, seed));
    vector<Trial> trials;
    Pair total{};
    while (!g.done()) {
        observe(g, seat, total);
        auto v = g.view(seat);
        auto r = opponents(g, seat);
        if (v.legal.size() > 1 && v.phase != "START" && v.left[0] > 0 && trials.size() < 3) {
            auto options = diverse::nominations(v);
            r[seat] = options.empty() ? b14(v).action : options.front().action;
            if (seed < 130000000 && r[seat] != balanceAction(v, pursuit::regular).action)
                throw std::logic_error("different choice");
            if (options.size() >= 2) {
                int best = -1;
                float value = -1.e9;
                int mode = rng() % 6;
                for (int i = 1; i < int(options.size()); i++) {
                    auto &o = options[i];
                    float q = o.value;
                    if (mode == 0)
                        q += 2.4f * o.x[28] + 1.1f * o.x[30];
                    if (mode == 1)
                        q -= 3 * o.x[4] + 5 * o.x[5];
                    if (mode == 2)
                        q += o.x[27];
                    if (mode == 3 && o.known)
                        q += .12f;
                    if (mode == 4 && !o.known)
                        q += .08f;
                    if (q > value) {
                        value = q;
                        best = i;
                    }
                }
                const auto &a = options.front(), &b = options.at(best);
                int percent = b.known ? 70 : 22;
                if (a.value - b.value > .25f)
                    percent /= 3;
                if (int(rng() % 100) < percent) {
                    auto correction = total;
                    auto y = finish(g, r, seat, b.action, correction);
                    trials.push_back({a.x, b.x, y, correction});
                }
            }
        } else
            r[seat] = balanceAction(v, pursuit::regular).action;
        g.advance(r);
    }
    auto y = sampled::utility(g, seat);
    for (auto &p : trials) {
        for (auto *f : {&p.x, &p.z})
            out.write((const char *)f->data(), sizeof(*f));
        for (auto *o : {&y, &p.alt})
            out.write((const char *)o->data(), sizeof(*o));
        for (int i = 0; i < 2; i++) {
            for (int j = 0; j < 8; j++)
                p.correction[i][j] = total[i][j] - p.correction[i][j];
            out.write((const char *)p.correction[i].data(), sizeof(p.correction[i]));
        }
    }
}
int main(int argc, char **argv) {
    if (argc != 4)
        return 2;
    int first = std::stoi(argv[1]), n = std::stoi(argv[2]);
    if (first < 129900000 || n < 1 || first > 131000000 - n)
        return 2;
    std::ofstream out(argv[3], std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    for (int i = 0; i < n; i++)
        sample(first + i, out);
    out.close();
}
