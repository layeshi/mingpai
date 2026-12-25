#include "options.hpp"
#include "../cs_chance.hpp"
#include "practice.hpp"
#include <chrono>
#include <fstream>
using namespace mingju;
using namespace mingju::regional;
namespace {
using Clock = std::chrono::steady_clock;
using Game = regional::Table;
struct End {
    sampled::Outcome y{};
    sampled::Pair control{};
    float net = 0;
};
struct Row {
    gpi::Input x;
    array<float, 15> meta;
    array<array<End, 3>, 3> z;
};
static_assert(sizeof(Row) == 1008 * sizeof(float));
void guard(Clock::time_point start) {
    if (Clock::now() - start >= std::chrono::milliseconds(500))
        throw std::runtime_error("decision timeout");
}
End rollout(Game g, int seat, int next) {
    End z{};
    while (!g.done()) {
        sampled::observe(g, seat, z.control);
        auto start = Clock::now();
        auto r = sampled::opponents(g, seat);
        r[seat] = gpi::policy(g.view(seat), next);
        guard(start);
        g.advance(r);
    }
    z.y = sampled::utility(g, seat);
    z.net = g.scores()[seat];
    return z;
}
void record(int seed, std::ofstream &out) {
    int seat = seed % 4;
    std::mt19937 gen(seed + 93071);
    int prefix = gen() % 3, target = gen() % 4, seen = 0;
    Game g(false, shuffleWall(108, seed));
    while (!g.done()) {
        auto start = Clock::now();
        auto r = sampled::opponents(g, seat);
        auto v = g.view(seat);
        if (v.phase == "START" || v.legal.size() == 1) {
            r[seat] = gpi::policy(v, prefix);
            guard(start);
            g.advance(r);
            continue;
        }
        gpi::Choices q(v);
        if (!q.differs() || seen++ != target) {
            r[seat] = q.action[prefix];
            guard(start);
            g.advance(r);
            continue;
        }
        Row a{};
        a.x = q.encode(v);
        guard(start);
        a.meta = {float(seed - 155260000), float(seat),        float(prefix),
                  float(target),           float(v.left[0]),   float(v.packs.size()),
                  float(v.legal.size()),   float(v.fan.total), float(v.actor == seat)};
        for (int i = 0; i < 3; i++) {
            a.meta[9 + i] = q.key[i];
            a.meta[12 + i] = actor::kind(q.action[i]);
            if (i != q.key[i]) {
                a.z[i] = a.z[q.key[i]];
                continue;
            }
            auto h = g;
            r[seat] = q.action[i];
            h.advance(r);
            for (int k = 0; k < 3; k++)
                a.z[i][k] = rollout(h, seat, k);
        }
        out.write((const char *)&a, sizeof(a));
        return;
    }
}
} // namespace
int main(int argc, char **argv) {
    if (argc != 4)
        return 2;
    int first = std::stoi(argv[1]), n = std::stoi(argv[2]);
    if (first < 155260000 || n < 1 || first > 155500000 - n)
        return 2;
    std::ofstream out(argv[3], std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    for (int i = 0; i < n; i++)
        record(first + i, out);
    out.close();
}
