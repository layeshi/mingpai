#include "choice.hpp"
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
    pair_gate::Input x;
    array<float, 9> meta;
    array<End, 3> result;
};
static_assert(sizeof(Row) == 608 * sizeof(float));

using Clock = std::chrono::steady_clock;
void guard(Clock::time_point start) {
    if (Clock::now() - start >= std::chrono::milliseconds(500))
        throw std::runtime_error("decision timeout");
}
End play(regional::Table g, Replies r, int seat, int branch, int n) {
    End z;
    bool hold = branch == 2;
    int draws = 0;
    r[seat] = branch == 1 ? "PENG" : "PASS";
    for (int i = 0; i < 350; i++) {
        auto v = g.view(seat);
        if (i) {
            sampled::observe(g, seat, z.control);
            auto start = Clock::now();
            r = sampled::opponents(g, seat);
            auto base = r[seat] = actor::historical(v, 5);
            if (hold) {
                if (v.left[0] <= 12 || !v.packs.empty() || draws >= 2 || pair_gate::pairs(v) > n)
                    hold = false;
                if (hold && v.actor != seat && (base == "PENG" || base.find("CHI ") == 0)) {
                    r[seat] = "PASS";
                    z.changes++;
                }
                draws += v.phase == "DRAW" && v.actor == seat && base.find("PLAY ") == 0;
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
        if (!pair_gate::eligible(v, base)) {
            guard(start);
            g.advance(r);
            continue;
        }
        Row row{};
        int n = pair_gate::pairs(v);
        row.x = pair_gate::encode(v, base);
        guard(start);
        row.meta = {
            float(seed - 155110000), float(seat),      float(base == "PENG"), float(n),
            float(v.tile),           float(v.left[0]), float(v.actor),        float(v.legal.size()),
            float(v.visible[v.tile])};
        for (int j = 0; j < 3; j++)
            row.result[j] = play(g, r, seat, j, n);
        if (!row.result[2].changes &&
            (row.result[0].net != row.result[2].net || row.result[0].y != row.result[2].y ||
             row.result[0].control != row.result[2].control))
            throw std::logic_error("inconsistent hold");
        out.write(reinterpret_cast<const char *>(&row), sizeof(row));
        return;
    }
}
} // namespace
int main(int argc, char **argv) {
    if (argc != 4)
        return 2;
    int first = std::stoi(argv[1]), n = std::stoi(argv[2]);
    if (n <= 0 || first < 155110000 || first > 155500000 - n)
        return 2;
    std::ofstream out(argv[3], std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    for (int i = 0; i < n; i++)
        game(first + i, out);
    out.close();
}
