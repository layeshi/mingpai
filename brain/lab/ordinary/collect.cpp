#include "gate.hpp"
#include "../cs_outcome.hpp"
#include "practice.hpp"
#include <chrono>
#include <fstream>
using namespace mingju;
using namespace mingju::regional;
namespace {
using Clock = std::chrono::steady_clock;
using Game = regional::Table;
struct Outcome {
    sampled::Outcome y;
    float net, action_count;
};
struct Row {
    array<float, 10> meta;
    array<Outcome, 5> z;
};
static_assert(sizeof(Row) == 60 * sizeof(float));
void guard(Clock::time_point start) {
    if (Clock::now() - start >= std::chrono::milliseconds(500))
        throw std::runtime_error("decision timeout");
}
Outcome finish(Game g, int seat, int k) {
    int times = 0;
    while (!g.done()) {
        auto start = Clock::now();
        auto r = sampled::opponents(g, seat);
        auto v = g.view(seat);
        if (!ordinary::committed(v) || v.fan.total > 1)
            throw std::logic_error("inconsistent scoring");
        times += v.legal.size() > 1;
        r[seat] = ordinary::play(v, k);
        guard(start);
        g.advance(r);
    }
    auto y = sampled::utility(g, seat);
    if (y[2])
        throw std::logic_error("unexpected high outcome");
    return {y, float(g.scores()[seat]), float(times)};
}
void record(int seed, std::ofstream &out) {
    int seat = seed % 4;
    Game g(false, shuffleWall(108, seed));
    Row row{};
    row.meta[0] = seed - 155350000;
    row.meta[1] = seat;
    while (!g.done()) {
        auto start = Clock::now();
        auto v = g.view(seat);
        if (v.legal.size() > 1 && ordinary::committed(v)) {
            int chows = 0;
            for (auto &p : v.packs)
                chows += p.type == 1;
            row.meta = {float(seed - 155350000),
                        float(seat),
                        1,
                        float(v.left[0]),
                        float(v.packs.size()),
                        float(chows),
                        float(v.legal.size()),
                        float(v.phase == "DISCARD"),
                        float(v.actor == seat),
                        float(v.fan.total)};
            for (int k = 0; k < 5; k++)
                row.z[k] = finish(g, seat, k);
            break;
        }
        auto r = sampled::opponents(g, seat);
        r[seat] = ordinary::play(v, 0);
        guard(start);
        g.advance(r);
    }
    if (g.done())
        row.z.fill({sampled::utility(g, seat), float(g.scores()[seat]), 0});
    out.write((const char *)&row, sizeof(row));
}
} // namespace
int main(int argc, char **argv) {
    if (argc != 4)
        return 2;
    int first = std::stoi(argv[1]), n = std::stoi(argv[2]);
    if (first < 155350000 || n <= 0 || first > 155450000 - n)
        return 2;
    std::ofstream out(argv[3], std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    for (int i = 0; i < n; i++)
        record(first + i, out);
    out.close();
}
