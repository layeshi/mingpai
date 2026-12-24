#include "b13.hpp"
#include "b14.hpp"
#include "practice.hpp"
#include "regional.hpp"
#include <fstream>
#include <random>
using mingju::regional::training::Candidate;
using namespace mingju;
using namespace mingju::regional;
// Strip Changsha bird multipliers to reduce label variance. Full payment
// and the original rule engine are used in every scored comparison.
int utility(const regional::Table &g, int seat) {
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
    return net / bonus;
}
Replies play(const regional::Table &g, int seat) {
    Replies a;
    for (int s = 0; s < 4; ++s) {
        auto w = g.view(s);
        a[s] = s == seat ? b13(w).action : choose(w, -1).action;
    }
    return a;
}
int finish(regional::Table g, Replies a, int seat, const Candidate &c) {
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
            auto rows = training::alternatives(v);
            if (rows.size() == 2) {
                // Keep the generator stream aligned with the initial run,
                // which drew an index before seeing that only two choices remain.
                rng();
                auto &x = rows[0], &y = rows[1];
                if (y.score > x.score - .6 || rng() % 4 == 0) {
                    int target = finish(g, a, seat, x) - finish(g, a, seat, y);
                    auto delta = x.x;
                    for (int i = 0; i < 256; i++)
                        delta[i] -= y.x[i];
                    delta[255] = target;
                    out.write(reinterpret_cast<const char *>(delta.data()), sizeof(delta));
                }
            }
        }
        g.advance(a);
    }
}
int main(int argc, char **argv) {
    if (argc != 4)
        return 2;
    int first = std::stoi(argv[1]), n = std::stoi(argv[2]);
    if (first < 0 || first > 100000000 || n < 1 || n > 1000000) return 2;
    std::ofstream out(argv[3], std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    for (int i = 0; i < n; i++)
        sample(first + i, out);
}
