#include "../switching/switch.hpp"
#include "../actor/returns.hpp"
#include "../futures/reshuffle.hpp"
#include "practice.hpp"
#include <chrono>
#include <fstream>
using namespace mingju;
using namespace mingju::regional;
namespace {
using Game = regional::Table;
using Clock = std::chrono::steady_clock;
struct Result {
    sampled::Outcome y;
    float net, fee;
};
struct Row {
    switching::Input x;
    array<float, 8> meta;
    array<array<Result, 2>, 8> trials;
};
static_assert(sizeof(Row) == 680 * sizeof(float));
void guard(Clock::time_point start) {
    if (Clock::now() - start >= std::chrono::milliseconds(500))
        throw std::runtime_error("decision timeout");
}
Replies actions(const Game &g, int seat) {
    auto start = Clock::now();
    auto r = sampled::opponents(g, seat);
    r[seat] = actor::historical(g.view(seat), 5);
    guard(start);
    return r;
}
Result finish(Game g, Replies r, int seat, bool take) {
    if (take)
        r[seat] = "HU";
    g.advance(r);
    if (take && !g.done())
        throw std::logic_error("unsettled ron");
    while (!g.done())
        g.advance(actions(g, seat));
    Result z{sampled::utility(g, seat), float(g.scores()[seat]), 0};
    for (auto &p : g.transfers())
        if (p.from == seat && (p.reason == "HU" || p.reason == "ROB"))
            z.fee += p.amount;
    return z;
}
void record(int seed, std::ofstream &out) {
    int seat = seed % 4;
    auto wall = shuffleWall(108, seed);
    Game g(false, wall);
    vector<Replies> prefix;
    std::mt19937 gen(seed + 96423);
    while (!g.done()) {
        auto r = actions(g, seat);
        auto v = g.view(seat);
        if (v.actor == seat || v.fan.total != 1 || r[seat] == "HU" ||
            std::find(v.legal.begin(), v.legal.end(), "HU") == v.legal.end()) {
            prefix.push_back(r);
            g.advance(r);
            continue;
        }
        Row row{};
        auto start = Clock::now();
        row.x = switching::encode(v, {r[seat], "HU"});
        guard(start);
        row.meta = {float(seed - 157400000),
                    float(seat),
                    float(v.actor),
                    float(v.left[0]),
                    float(actor::kind(r[seat])),
                    float(v.packs.size()),
                    float(v.tile),
                    float(v.phase == "ROB")};
        for (int k = 0; k < 8; k++) {
            auto h = k ? training::replicate(g, wall, prefix, gen) : g;
            if (k && (actions(h, seat) != r ||
                      switching::encode(h.view(seat), {r[seat], "HU"}) != row.x))
                throw std::logic_error("changed prefix");
            row.trials[k][0] = finish(h, r, seat, false);
            row.trials[k][1] = finish(h, r, seat, true);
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
    if (n <= 0 || first < 157400000 || first > 158000000 - n)
        return 2;
    std::ofstream out(argv[3], std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    for (int i = 0; i < n; i++)
        record(first + i, out);
    out.close();
}
