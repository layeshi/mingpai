#include "choice.hpp"
#include "../cs_chance.hpp"
#include "practice.hpp"
#include <fstream>
using namespace mingju;
using namespace mingju::regional;
namespace {
struct End {
    sampled::Outcome y{};
    sampled::Pair control{};
    float net = 0, flush = 0, pung = 0, seven = 0, changes = 0;
};
struct Row {
    suit_choice::Input x;
    array<float, 9> meta;
    array<End, 3> result;
};
static_assert(sizeof(Row) == 384 * sizeof(float));
string choose794(const View &v) {
    return v.legal.size() == 1 ? v.legal.front() : balanceAction(v, later::fixed).action;
}
End play(regional::Table g, Replies r, int seat, int branch) {
    End z;
    z.changes = branch > 0;
    for (int i = 0; i < 350; i++) {
        auto v = g.view(seat);
        if (i) {
            sampled::observe(g, seat, z.control);
            r = sampled::opponents(g, seat);
            r[seat] = choose794(v);
            if (branch == 2) {
                suit_choice::Choice q(v, r[seat]);
                if (q.mode) {
                    r[seat] = q.alt;
                    z.changes++;
                }
            }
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
        auto r = sampled::opponents(g, seat);
        auto base = r[seat] = choose794(v);
        suit_choice::Choice q(v, base);
        if (!q.mode) {
            g.advance(r);
            continue;
        }
        Row row{};
        row.x = suit_choice::encode(v, base, q);
        row.meta = {float(seed - 154480000),
                    float(seat),
                    float(q.mode),
                    float(q.suit),
                    float(q.cards),
                    float(v.left[0]),
                    float(v.packs.size()),
                    float(actor::kind(base)),
                    float(actor::kind(q.alt))};
        row.result[0] = play(g, r, seat, 0);
        r[seat] = q.alt;
        row.result[1] = play(g, r, seat, 1);
        row.result[2] = play(g, r, seat, 2);
        if (row.result[2].changes == 1 &&
            (row.result[1].y != row.result[2].y || row.result[1].net != row.result[2].net ||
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
    if (n <= 0 || first < 154480000 || first > 154800000 - n)
        return 2;
    std::ofstream out(argv[3], std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    for (int i = 0; i < n; i++)
        game(first + i, out);
    out.close();
}
