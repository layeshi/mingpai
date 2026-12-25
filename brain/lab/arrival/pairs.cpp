#include "two.hpp"
#include "../cs_chance.hpp"
#include "practice.hpp"
#include <chrono>
#include <fstream>
using namespace mingju;
using namespace mingju::regional;
namespace {
struct End {
    sampled::Outcome y{};
    sampled::Pair c{};
    array<float, 8> meta{};
};
End finish(regional::Table g, int seat, Replies r) {
    g.advance(r);
    End end;
    while (!g.done()) {
        sampled::observe(g, seat, end.c);
        r = sampled::opponents(g, seat);
        r[seat] = actor::historical(g.view(seat), 5);
        g.advance(r);
    }
    end.y = sampled::utility(g, seat);
    end.meta[0] = g.scores()[seat];
    return end;
}
void game(int seed, std::ofstream &out) {
    int seat = seed % 4;
    regional::Table g(false, shuffleWall(108, seed));
    while (!g.done()) {
        auto v = g.view(seat);
        auto r = sampled::opponents(g, seat);
        r[seat] = actor::historical(v, 5);
        auto start = std::chrono::steady_clock::now();
        arrival::two::Pair p(v, r[seat], seed < 153530000);
        double ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        if (ms >= 500)
            throw std::logic_error("slow branch");
        if (p.alt >= 0) {
            auto a = finish(g, seat, r);
            r[seat] = v.legal.at(p.alt);
            auto b = finish(g, seat, r);
            array<float, 8> meta{float(seed - 153530000), float(seat),
                                 float(p.original),       float(p.alt),
                                 float(v.legal.size()),   float(v.left[0]),
                                 float(v.packs.size()),   float(v.phase == "DISCARD")};
            static_assert(sizeof(End) == 32 * sizeof(float));
            out.write((char *)p.features.data(), sizeof(p.features));
            out.write((char *)meta.data(), sizeof(meta));
            out.write((char *)&a, sizeof(End));
            out.write((char *)&b, sizeof(End));
            return;
        }
        g.advance(r);
    }
}
} // namespace
int main(int argc, char **argv) {
    if (argc != 4)
        return 2;
    int first = std::stoi(argv[1]), n = std::stoi(argv[2]);
    if (first < 153520000 || n < 1 || first > 153578000 - n)
        return 2;
    std::ofstream out(argv[3], std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    for (int i = 0; i < n; i++)
        game(first + i, out);
    out.close();
}
