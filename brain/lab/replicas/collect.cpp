// Only the label generator sees the table, future stock and all four replies.
#include "option.hpp"
#include "../futures/reshuffle.hpp"
#include "practice.hpp"
#include <chrono>
#include <fstream>
using namespace mingju;
using namespace mingju::regional;
namespace {
using Game = regional::Table;
using Clock = std::chrono::steady_clock;
struct Input {
    actor::Features x;
    replicas::Predictions p;
};
struct Outcome {
    actor::Events y;
    float net, immediate, left, steps;
};
struct Row {
    array<Input, 2> inputs;
    array<float, 16> meta;
    array<array<Outcome, 2>, 16> labels;
};
static_assert(sizeof(Row) == 896 * sizeof(float));
void guard(Clock::time_point start) {
    if (Clock::now() - start >= std::chrono::milliseconds(500))
        throw std::runtime_error("decision timeout");
}
Outcome finish(Game g, Replies r, int seat, const string &move) {
    bool discard = actor::kind(move) == actor::Play;
    r[seat] = move;
    g.advance(r);
    int steps = 0;
    int left = 0;
    while (!g.done()) {
        auto start = Clock::now();
        if (++steps > 350)
            throw std::logic_error("episode too long");
        auto v = g.view(seat);
        left = v.left[0];
        auto q = sampled::opponents(g, seat);
        q[seat] = actor::historical(v, 5);
        guard(start);
        g.advance(q);
    }
    auto y = actor::classify(g, seat);
    return {y, float(g.scores()[seat]), float(discard && steps == 1 && (y[4] || y[5])), float(left),
            float(steps)};
}
void record(int seed, std::ofstream &out) {
    int seat = seed % 4;
    std::mt19937 gen(seed + 287211);
    bool defense = gen() % 2;
    int target = gen() % 3, current = 0;
    auto wall = shuffleWall(108, seed);
    Game g(false, wall);
    vector<Replies> prefix;
    while (!g.done()) {
        auto start = Clock::now();
        auto v = g.view(seat);
        auto r = sampled::opponents(g, seat);
        string base = r[seat] = actor::historical(v, 5);
        replicas::Option q(v, base, defense);
        guard(start);
        if (q.action.empty() || current++ != target) {
            prefix.push_back(r);
            g.advance(r);
            continue;
        }
        Row row{};
        row.inputs[0] = {q.old.x, q.old.p};
        row.inputs[1] = {q.alt.x, q.alt.p};
        row.meta = {float(seed - 155200000),
                    float(seat),
                    float(defense),
                    float(target),
                    float(v.left[0]),
                    float(v.packs.size()),
                    float(v.legal.size()),
                    float(v.phase == "DISCARD"),
                    float(actor::kind(base)),
                    float(actor::kind(q.action)),
                    q.old.score(defense),
                    q.alt.score(defense),
                    q.old.high,
                    q.alt.high,
                    q.old.risk,
                    q.alt.risk};
        for (size_t k = 0; k < row.labels.size(); k++) {
            auto h = k ? training::replicate(g, wall, prefix, gen) : g;
            if (k) {
                auto before = Clock::now();
                auto u = h.view(seat);
                auto repeated = sampled::opponents(h, seat);
                repeated[seat] = actor::historical(u, 5);
                replicas::Option same(u, repeated[seat], defense);
                guard(before);
                if (repeated != r || same.action != q.action || same.old.x != q.old.x ||
                    same.alt.x != q.alt.x || same.old.p != q.old.p || same.alt.p != q.alt.p)
                    throw std::logic_error("changed observation");
            }
            row.labels[k][0] = finish(h, r, seat, base);
            row.labels[k][1] = finish(h, r, seat, q.action);
        }
        out.write(reinterpret_cast<const char *>(&row), sizeof(row));
        return;
    }
}
} // namespace
int main(int argc, char **argv) {
    if (argc != 4)
        return 2;
    int first = std::stoi(argv[1]), n = std::stoi(argv[2]);
    if (n <= 0 || first < 155200000 || first > 155500000 - n)
        return 2;
    std::ofstream out(argv[3], std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    for (int i = 0; i < n; i++)
        record(first + i, out);
    out.close();
}
