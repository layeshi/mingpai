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
    float net = 0, liability = 0, immediate = 0, changes = 0;
};
struct Row {
    switching::Input x;
    array<float, 8> meta;
    array<End, 3> branches;
};
static_assert(sizeof(Row) == 604 * sizeof(float));
void guard(Clock::time_point start) {
    if (Clock::now() - start >= std::chrono::milliseconds(500))
        throw std::runtime_error("decision timeout");
}
End finish(Game g, Replies r, int seat, int mode) {
    End z;
    g.advance(r);
    int count = 0;
    while (!g.done()) {
        if (++count > 350)
            throw std::logic_error("episode too long");
        sampled::observe(g, seat, z.control);
        auto start = Clock::now();
        auto v = g.view(seat);
        r = sampled::opponents(g, seat);
        if (mode == 2) {
            small_loss::Choice a(v);
            r[seat] = a.changed ? a.alternate : a.primary;
            z.changes += a.changed;
        } else
            r[seat] = switching::policy(v, false);
        guard(start);
        g.advance(r);
    }
    z.net = g.scores()[seat];
    z.y = sampled::utility(g, seat);
    for (auto &p : g.transfers())
        if (p.from == seat && (p.reason == "HU" || p.reason == "ROB"))
            z.liability += p.amount;
    if ((z.liability > 0) != bool(z.y[3]))
        throw std::logic_error("liability");
    if (count == 1 && z.y[3])
        z.immediate = z.y[4];
    return z;
}
void record(int seed, std::ofstream &out) {
    int seat = seed % 4;
    Game g(false, shuffleWall(108, seed));
    while (!g.done()) {
        auto start = Clock::now();
        auto v = g.view(seat);
        auto r = sampled::opponents(g, seat);
        small_loss::Choice a(v);
        r[seat] = a.primary;
        guard(start);
        if (!a.changed) {
            g.advance(r);
            continue;
        }
        Row row{};
        row.x = a.input;
        row.meta = {float(seed - 157100000),
                    float(seat),
                    float(v.phase == "DISCARD"),
                    float(v.left[0]),
                    float(v.packs.size()),
                    float(parse(a.primary.substr(5))),
                    float(parse(a.alternate.substr(5))),
                    float(v.legal.size())};
        row.branches[0] = finish(g, r, seat, 0);
        r[seat] = a.alternate;
        for (int k : {1, 2})
            row.branches[k] = finish(g, r, seat, k);
        auto &b = row.branches[1];
        auto &c = row.branches[2];
        if (!c.changes &&
            (b.net != c.net || b.y != c.y || b.liability != c.liability || b.control != c.control))
            throw std::logic_error("inconsistent continuation");
        out.write((const char *)&row, sizeof(row));
        return;
    }
}
} // namespace
int main(int argc, char **argv) {
    if (argc != 4)
        return 2;
    int first = std::stoi(argv[1]), n = std::stoi(argv[2]);
    if (first < 157100000 || n <= 0 || first > 157500000 - n)
        return 2;
    std::ofstream out(argv[3], std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    for (int i = 0; i < n; i++)
        record(first + i, out);
    out.close();
}
