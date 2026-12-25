#include "../src/b15_sc_accept.hpp"
#include "practice.hpp"
#include "sc_chance.hpp"
#include <random>
#include <fstream>
using namespace mingju;
using namespace mingju::regional;
using namespace mingju::regional::balance;
// Frozen midpoint of the first Sichuan full-game training.
constexpr Balance teacher = teacherPolicy();
using Outcome = array<float, 8>;
Outcome settle(const regional::Table &g, int seat) {
    Outcome y{};
    y[0] = g.scores()[seat];
    for (auto &p : g.transfers()) {
        int delta = ((p.to == seat) - (p.from == seat)) * p.amount;
        if (p.reason == "CHECK")
            y[5] += delta;
        if (p.reason == "GANG")
            y[6] += delta;
        if (p.reason != "SELF" && p.reason != "HU" && p.reason != "ROB")
            continue;
        if (p.to == seat) {
            y[1] = 1;
            y[2] = p.amount >= 2;
            y[7] = p.reason == "SELF";
        }
        if (p.from == seat && p.reason != "SELF") {
            y[3] = 1;
            y[4] += p.amount;
        }
    }
    return y;
}
Replies others(const regional::Table &g, int seat) {
    Replies r;
    for (int s = 0; s < 4; s++)
        if (s != seat) {
            auto v = g.view(s);
            r[s] = choose(v, v.lack[s]).action;
        }
    return r;
}
Outcome alternate(regional::Table g, int seat, Replies r, const string &op,
                  const Balance &policy = teacher, chance::Adjustment *acc = nullptr) {
    r[seat] = op;
    g.advance(r);
    while (!g.done()) {
        if (acc)
            chance::observe(g, seat, *acc);
        r = others(g, seat);
        r[seat] = balanceAction(g.view(seat), policy).action;
        g.advance(r);
    }
    return settle(g, seat);
}
void collect(int seed, std::ofstream &out) {
    int seat = seed % 4;
    regional::Table g(true, shuffleWall(108, seed));
    while (!g.done()) {
        auto v = g.view(seat);
        auto r = others(g, seat);
        if (offerwin::offered(v)) {
            auto x = offerwin::encode(v);
            auto a = alternate(g, seat, r, "HU", closingBase());
            chance::Adjustment corr{};
            auto b = alternate(g, seat, r, "PASS", closingBase(), &corr);
            if (a[1] != 1 || a[2] != x[224])
                throw std::logic_error("win classification");
            for (int k = 0; k < 8; k++)
                b[k] -= a[k];
            out.write((const char *)x.data(), sizeof(x));
            out.write((const char *)b.data(), sizeof(b));
            for (auto &z : corr)
                out.write((const char *)z.data(), sizeof(z));
            return;
        }
        r[seat] = balanceAction(v, closingBase()).action;
        g.advance(r);
        if (g.retired(seat))
            return;
    }
}
int main(int argc, char **argv) {
    if (argc != 4)
        return 2;
    int first = std::stoi(argv[1]), n = std::stoi(argv[2]);
    if (first < 133900000 || n < 1 || first > 135000000 - n)
        return 2;
    std::ofstream out(argv[3], std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    for (int i = 0; i < n; i++)
        collect(first + i, out);
    out.close();
}
