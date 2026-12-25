#include "b13.hpp"
#include "b14.hpp"
#include "b15_cs.hpp"
#include "practice.hpp"
#include "regional.hpp"
#include <fstream>
#include <random>
using Candidate = mingju::regional::balance::Choice;
using namespace mingju;
using namespace mingju::regional;
// Strip Changsha bird multipliers to reduce label variance. Full payment
// and the original rule engine are used in every scored comparison.
using Outcome = std::array<float, 8>;
Outcome utility(const regional::Table &g, int seat) {
    int bonus = 1, winner = -1;
    if (!g.events().empty())
        for (auto &p : g.transfers())
            if (p.reason == "HU" || p.reason == "ROB" || p.reason == "SELF")
                winner = p.to;
    for (auto &event : g.events())
        if (event.find("BIRD ") == 0)
            bonus += (parse(event.substr(5, 2)) % 9 % 4 == winner) +
                     (parse(event.substr(8, 2)) % 9 % 4 == winner);
    int net = 0;
    for (auto &p : g.transfers())
        if (p.reason != "SHOW")
            net += p.amount * ((p.to == seat) - (p.from == seat));
    Outcome y{};
    y[0] = float(net) / bonus;
    for (auto &p : g.transfers())
        if (p.reason != "SHOW") {
            if (p.to == seat) {
                y[1] = 1;
                y[2] = p.amount >= 6;
                y[5] = p.reason == "SELF";
                y[6] = y[5] * y[2];
            } else if (p.from == seat && p.reason != "SELF") {
                y[3] = 1;
                y[4] = float(p.amount) / bonus;
            } else if (p.from == seat)
                y[7] = 1;
        }
    return y;
}
Replies play(const regional::Table &g, int seat) {
    Replies a;
    for (int s = 0; s < 4; ++s) {
        auto w = g.view(s);
        a[s] = s == seat ? b13(w).action : choose(w, -1).action;
    }
    return a;
}
Outcome finish(regional::Table g, Replies a, int seat, const Candidate &c) {
    a[seat] = c.action;
    g.advance(a);
    bool response = c.action == "PENG" || c.action.find("CHI ") == 0;
    while (!g.done()) {
        auto w = g.view(seat);
        a = play(g, seat);
        if (response && w.actor == seat && w.phase == "DISCARD")
            a[seat] = "PLAY " + code(c.discard);
        g.advance(a);
        response = false;
    }
    return utility(g, seat);
}
void sample(int seed, std::ofstream &out) {
    std::mt19937 rng(seed + 101);
    int seat = seed % 4;
    regional::Table g(false, shuffleWall(108, seed));
    while (!g.done()) {
        auto v = g.view(seat);
        Replies a = play(g, seat);
        if (v.legal.size() >= 2 && a[seat] != "HU" && v.phase != "START" &&
            (v.actor != seat || rng() % 3 == 0)) {
            auto rows = balance::shortlist(v, 6, 1u + rng() % 1000000);
            if (rows.size() == 2) {
                auto &x = rows[0], &z = rows[1];
                auto y = finish(g, a, seat, x), q = finish(g, a, seat, z);
                out.write((const char *)x.x.data(), sizeof(x.x));
                out.write((const char *)z.x.data(), sizeof(z.x));
                out.write((const char *)y.data(), sizeof(y));
                out.write((const char *)q.data(), sizeof(q));
            }
        }
        g.advance(a);
    }
}
int main(int argc, char **argv) {
    if (argc != 4)
        return 2;
    int first = std::stoi(argv[1]), n = std::stoi(argv[2]);
    if (first < 0 || first > 179000000 || n < 1 || n > 1000000)
        return 2;
    std::ofstream out(argv[3], std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    for (int i = 0; i < n; i++)
        sample(first + i, out);
}
