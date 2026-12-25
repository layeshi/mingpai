#include "choice.hpp"
#include "../cs_chance.hpp"
#include "practice.hpp"
#include <chrono>
#include <fstream>
using namespace mingju;
using namespace mingju::regional;
namespace {
using Game = regional::Table;
using Clock = std::chrono::steady_clock;
struct End {
    sampled::Outcome y{};
    sampled::Pair control{};
    float net = 0, fee = 0, first = 0, flush = 0, changes = 0, pung = 0, first_suit = -1, seven = 0;
};
struct Row {
    switching::Input x;
    array<float, 12> meta;
    array<End, 3> result;
};
static_assert(sizeof(Row) == 620 * sizeof(float));
void guard(Clock::time_point start) {
    if (Clock::now() - start >= std::chrono::milliseconds(500))
        throw std::runtime_error("decision timeout");
}
End play(Game g, Replies r, int seat, bool afterward) {
    End z{};
    for (int step = 0; step < 350; step++) {
        auto v = g.view(seat);
        if (step) {
            if (!v.packs.empty() && !z.first) {
                z.first = v.packs.front().type;
                z.first_suit = v.packs.front().tile / 9;
            }
            sampled::observe(g, seat, z.control);
            auto start = Clock::now();
            r = sampled::opponents(g, seat);
            r[seat] = actor::historical(v, 5);
            if (afterward) {
                auto other = closed_suit::Choice(v, r[seat]).move;
                z.changes += other != r[seat];
                r[seat] = other;
            }
            guard(start);
        }
        g.advance(r);
        if (!g.done())
            continue;
        z.net = g.scores()[seat];
        z.y = sampled::utility(g, seat);
        for (auto &p : g.transfers())
            if (p.from == seat && (p.reason == "HU" || p.reason == "ROB"))
                z.fee += p.amount;
        if (z.y[2]) {
            if (v.fan.total != 6 || r[seat] != "HU")
                throw std::logic_error("win mismatch");
            auto h = v.hand;
            if (v.actor != seat)
                ++h[v.tile];
            unsigned mask = 0;
            for (int t = 0; t < 27; t++)
                if (h[t])
                    mask |= 1u << (t / 9);
            for (auto &p : v.packs)
                mask |= 1u << (p.tile / 9);
            z.flush = __builtin_popcount(mask) == 1;
            z.seven = v.packs.empty();
            z.pung = 1;
            int eye = 0;
            for (auto &p : v.packs)
                z.pung *= p.type != 1;
            for (int c : h) {
                z.seven *= c % 2 == 0;
                z.pung *= (c == 0 || c == 2 || c == 3);
                eye += c == 2;
            }
            z.pung *= eye == 1;
            if (!(z.pung || z.seven || z.flush))
                throw std::logic_error("unknown shape");
            if (points(h, v.packs, -1) != 6 || (z.first == 1 && !z.flush))
                throw std::logic_error("shape mismatch");
        }
        return z;
    }
    throw std::logic_error("long episode");
}
void record(int seed, std::ofstream &out) {
    int seat = seed % 4;
    Game g(false, shuffleWall(108, seed));
    while (!g.done()) {
        auto start = Clock::now();
        auto v = g.view(seat);
        auto r = sampled::opponents(g, seat);
        auto old = r[seat] = actor::historical(v, 5);
        closed_suit::Choice q(v, old);
        auto alt = q.move;
        if (old == alt) {
            guard(start);
            g.advance(r);
            continue;
        }
        Row row{};
        row.x = switching::encode(v, {old, alt});
        row.meta = {float(seed - 158400000),
                    float(seat),
                    float(v.left[0]),
                    float(v.tile),
                    float(q.cards),
                    float(q.pairs),
                    float(parse(old.substr(5))),
                    float(parse(alt.substr(5))),
                    float(q.baseFit),
                    float(q.altFit),
                    float(v.legal.size()),
                    float(v.hand[parse(old.substr(5))])};
        guard(start);
        for (int k = 0; k < 3; k++) {
            r[seat] = k ? alt : old;
            row.result[k] = play(g, r, seat, k == 2);
        }
        out.write((const char *)&row, sizeof(row));
        return;
    }
}
} // namespace
int main(int argc, char **argv) {
    if (argc != 4)
        return 2;
    int first = std::stoi(argv[1]), n = std::stoi(argv[2]);
    if (n <= 0 || first < 158400000 || first > 158800000 - n)
        return 2;
    std::ofstream out(argv[3], std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    for (int i = 0; i < n; i++)
        record(first + i, out);
    out.close();
}
