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
    float net = 0, fee = 0, first = 0, flush = 0, changes = 0, called = 0, first_suit = -1,
          steps = 0;
};
struct Row {
    switching::Input x;
    array<float, 12> meta;
    array<End, 4> result;
};
static_assert(sizeof(Row) == 652 * sizeof(float));
void guard(Clock::time_point start) {
    if (Clock::now() - start >= std::chrono::milliseconds(500))
        throw std::runtime_error("decision timeout");
}
End play(Game g, Replies r, int seat, bool afterward) {
    End z{};
    for (int step = 0; step < 350; step++) {
        auto v = g.view(seat);
        if (step) {
            if (step == 1)
                z.called = v.phase == "DISCARD" && v.actor == seat && !v.packs.empty() &&
                           v.packs.front().type == 1;
            if (!v.packs.empty() && !z.first) {
                z.first = v.packs.front().type;
                z.first_suit = v.packs.front().tile / 9;
            }
            sampled::observe(g, seat, z.control);
            auto start = Clock::now();
            r = sampled::opponents(g, seat);
            r[seat] = actor::historical(v, 5);
            if (afterward && open_flush::continuing(v) && v.legal.size() > 1) {
                auto other = actor::historical(v, 3);
                z.changes += other != r[seat];
                r[seat] = other;
                z.steps++;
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
        auto alt = open_flush::opening(v) ? actor::historical(v, 3) : old;
        if (!open_flush::opening(v) || (!open_flush::chow(old) && !open_flush::chow(alt))) {
            guard(start);
            g.advance(r);
            continue;
        }
        Row row{};
        row.x = switching::encode(v, {old, alt});
        int count = 0, pairs = 0;
        for (int t = 0; t < 27; t++) {
            count += (t / 9 == v.tile / 9) * v.hand[t];
            pairs += v.hand[t] >= 2;
        }
        row.meta = {float(seed - 158000000),
                    float(seat),
                    float(v.left[0]),
                    float(v.tile),
                    float(count),
                    float(pairs),
                    float(actor::kind(old)),
                    float(actor::kind(alt)),
                    float(old == alt),
                    float(actor::indexOf(v, old)),
                    float(actor::indexOf(v, alt)),
                    float(v.legal.size())};
        guard(start);
        for (int k = 0; k < 4; k++) {
            if ((k & 1) && old == alt) {
                row.result[k] = row.result[k - 1];
                continue;
            }
            r[seat] = (k & 1) ? alt : old;
            row.result[k] = play(g, r, seat, k >= 2);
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
    if (n <= 0 || first < 158000000 || first > 158400000 - n)
        return 2;
    std::ofstream out(argv[3], std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    for (int i = 0; i < n; i++)
        record(first + i, out);
    out.close();
}
