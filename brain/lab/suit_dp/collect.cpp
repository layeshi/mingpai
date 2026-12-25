#include "../actor/returns.hpp"
#include "solver.hpp"
#include <iostream>
#include "../cs_chance.hpp"
#include "practice.hpp"
#include <fstream>
#include <chrono>
using namespace mingju;
using namespace mingju::regional;
namespace {
struct End {
    sampled::Outcome y{};
    sampled::Pair control{};
    float net = 0, flush = 0, pung = 0, seven = 0, changes = 0;
};
struct Row {
    switching::Input x;
    array<float, 9> meta;
    array<End, 3> result;
};
static_assert(sizeof(Row) == 608 * sizeof(float));

int checks = 0, limited = 0, peak = 0;
using Clock = std::chrono::steady_clock;
void guard(Clock::time_point start) {
    peak = std::max(
        peak,
        int(std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - start).count()));
    if (Clock::now() - start >= std::chrono::milliseconds(500))
        throw std::runtime_error("decision timeout");
}
End play(regional::Table g, Replies r, int seat, int branch) {
    End z{};

    for (int i = 0; i < 350; i++) {
        auto v = g.view(seat);
        if (i) {
            sampled::observe(g, seat, z.control);
            auto start = Clock::now();
            r = sampled::opponents(g, seat);
            r[seat] = actor::historical(v, 5);
            if (branch == 2) {
                suit_dp::Choice q(v, r[seat]);
                if (q.mode) {
                    r[seat] = q.alt;
                    z.changes++;
                }
            }
            guard(start);
        }
        g.advance(r);
        if (!g.done())
            continue;
        z.y = sampled::utility(g, seat);
        z.net = g.scores()[seat];
        if (z.y[2]) {
            if (r[seat] != "HU" || v.fan.total != 6)
                throw std::logic_error("invalid winner");
            auto h = v.hand;
            if (v.actor != seat)
                ++h[v.tile];
            unsigned suits = 0;
            int eye = 0;
            bool seven = v.packs.empty(), pung = true;
            for (int t = 0; t < 27; t++)
                if (h[t]) {
                    suits |= 1u << (t / 9);
                    seven &= h[t] % 2 == 0;
                    eye += h[t] == 2;
                    pung &= h[t] == 2 || h[t] == 3;
                }
            for (auto &p : v.packs) {
                suits |= 1u << (p.tile / 9);
                pung &= p.type != 1;
            }
            z.flush = __builtin_popcount(suits) == 1;
            z.pung = pung && eye == 1;
            z.seven = seven;
            if (!z.flush && !z.pung && !z.seven)
                throw std::logic_error("unclassified big win");
        }
        return z;
    }
    throw std::logic_error("episode too long");
}
void game(int seed, std::ofstream &out) {
    int seat = seed % 4;
    regional::Table g(false, shuffleWall(108, seed));
    while (!g.done()) {
        auto v = g.view(seat);

        auto start = Clock::now();
        auto r = sampled::opponents(g, seat);
        auto base = r[seat] = actor::historical(v, 5);
        suit_dp::Choice q(v, base);
        checks += q.states > 0;
        limited += q.limited;
        if (!q.mode) {
            guard(start);
            g.advance(r);
            continue;
        }
        Row row{};
        row.x = switching::encode(v, {base, q.alt});
        guard(start);
        row.meta = {
            float(seed - 155700000), float(seat),      float(q.mode),         float(q.off),
            float(q.states),         float(v.left[0]), float(v.packs.size()), float(q.before),
            float(q.after)};
        row.result[0] = play(g, r, seat, 0);
        r[seat] = q.alt;
        row.result[1] = play(g, r, seat, 1);
        row.result[2] = play(g, r, seat, 2);
        if (!row.result[2].changes &&
            (row.result[1].net != row.result[2].net || row.result[1].y != row.result[2].y ||
             row.result[1].control != row.result[2].control))
            throw std::logic_error("inconsistent repeat");
        out.write(reinterpret_cast<const char *>(&row), sizeof(row));
        return;
    }
}
} // namespace
int main(int argc, char **argv) {
    if (argc != 4)
        return 2;
    int first = std::stoi(argv[1]), n = std::stoi(argv[2]);
    if (n <= 0 || first < 155700000 || first > 155950000 - n)
        return 2;
    std::ofstream out(argv[3], std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    for (int i = 0; i < n; i++)
        game(first + i, out);
    out.close();
    std::cout << checks << " " << limited << " " << peak << "\n";
}
