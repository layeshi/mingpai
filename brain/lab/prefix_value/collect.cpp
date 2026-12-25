#include "pay.hpp"
namespace {
struct Row {
    int seed, seat, other, index, step, left, packs, first, one, old, alt, offered;
    Pay value;
};
static_assert(sizeof(Row) == 28 * sizeof(int32_t));
Pay finish(Game g, int seat, Replies r) {
    for (int k = 0; k < 350; k++) {
        auto v = g.view(seat);
        if (k) {
            auto start = Clock::now();
            r = sampled::opponents(g, seat);
            r[seat] = actor::historical(v, 5);
            guard(start);
        }
        g.advance(r);
        if (g.done())
            return end(g, v, seat, r[seat]);
    }
    throw std::logic_error("long finish");
}
void path(int seed, int other, std::ofstream &out) {
    int seat = seed % 4;
    Game g(false, shuffleWall(108, seed));
    bool verify = seed < 158801000;
    Pay ref{};
    int n = 0;
    for (int step = 0; step < 350; step++) {
        auto start = Clock::now();
        auto v = g.view(seat);
        auto r = sampled::opponents(g, seat);
        auto base = r[seat] = actor::historical(v, 5);
        auto alt = other == 14 ? actor::historical(v, 3) : switching::policy(v, true);
        guard(start);
        if (base != alt) {
            auto before = finish(g, seat, r);
            if (verify && n && ref != before)
                throw std::logic_error("next mismatch");
            int first = v.packs.empty() ? 0 : v.packs.front().type;
            int one = first && std::all_of(v.packs.begin(), v.packs.end(), [&](auto &p) {
                          return p.tile / 9 == v.packs.front().tile / 9;
                      });
            Row row{seed,
                    seat,
                    other,
                    n++,
                    step,
                    v.left[0],
                    int(v.packs.size()),
                    first,
                    one,
                    actor::kind(base),
                    actor::kind(alt),
                    v.fan.total,
                    before};
            out.write((const char *)&row, sizeof(row));
            r[seat] = alt;
            if (verify)
                ref = finish(g, seat, r);
        }
        g.advance(r);
        if (g.done()) {
            auto final = end(g, v, seat, r[seat]);
            if (verify && n && final != ref)
                throw std::logic_error("final mismatch");
            Row row{seed, seat, other, n, step + 1, -1, -1, -1, -1, -1, -1, -1, final};
            out.write((const char *)&row, sizeof(row));
            return;
        }
    }
    throw std::logic_error("long path");
}
} // namespace
int main(int argc, char **argv) {
    if (argc != 4)
        return 2;
    int first = std::stoi(argv[1]), n = std::stoi(argv[2]);
    if (n <= 0 || first < 158800000 || first > 159000000 - n)
        return 2;
    std::ofstream out(argv[3], std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    for (int i = 0; i < n; i++)
        for (int other : {14, 794})
            path(first + i, other, out);
    out.close();
}
