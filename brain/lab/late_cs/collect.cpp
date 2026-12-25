#include "options.hpp"
#include "../cs_chance.hpp"
#include "practice.hpp"
#include <chrono>
#include <fstream>
using namespace mingju;
using namespace mingju::regional;
namespace {
using Clock = std::chrono::steady_clock;
void guard(Clock::time_point t) {
    if (Clock::now() - t >= std::chrono::milliseconds(500))
        throw std::runtime_error("decision timeout");
}
struct Row {
    latecs::Input x;
    array<float, 16> meta;
    sampled::Outcome y;
    sampled::Pair control;
};
static_assert(sizeof(Row) == 296 * sizeof(float));
void finish(regional::Table g, Replies r, int seat, Row &row) {
    g.advance(r);
    bool immediate = true;
    while (!g.done()) {
        auto v = g.view(seat);
        sampled::observe(g, seat, row.control);
        auto start = Clock::now();
        r = sampled::opponents(g, seat);
        r[seat] = actor::historical(v, 5);
        guard(start);
        if (immediate) {
            if (v.phase != "PLAY" || v.actor != seat)
                throw std::logic_error("discard not executed");
            row.meta[10] = std::find(r.begin(), r.end(), "HU") != r.end();
            immediate = false;
        }
        g.advance(r);
    }
    row.y = sampled::utility(g, seat);
    row.meta[11] = g.scores()[seat];
    if (row.meta[10] && !row.y[3])
        throw std::logic_error("no immediate payment");
}
void game(int seed, std::ofstream &out) {
    int seat = seed % 4;
    regional::Table g(false, shuffleWall(108, seed));
    while (!g.done()) {
        auto v = g.view(seat);
        auto start = Clock::now();
        auto r = sampled::opponents(g, seat);
        auto base = r[seat] = actor::historical(v, 5);
        latecs::Options opt(v, base);
        guard(start);
        if (opt.ids.empty()) {
            g.advance(r);
            continue;
        }
        for (size_t j = 0; j < v.legal.size(); j++) {
            bool original = int(j) == opt.base;
            bool eligible = std::find(opt.ids.begin(), opt.ids.end(), j) != opt.ids.end();
            Row row{};
            row.x = latecs::encode(opt.rows[j]);
            row.meta = {float(seed - 154880000),
                        float(seat),
                        float(v.left[0]),
                        float(v.legal.size()),
                        float(j),
                        float(original),
                        float(eligible),
                        float(v.packs.size()),
                        float(parse(v.legal[j].substr(5))),
                        float(v.phase == "DISCARD")};
            if (eligible || original) {
                r[seat] = v.legal[j];
                finish(g, r, seat, row);
            }
            out.write(reinterpret_cast<const char *>(&row), sizeof(row));
        }
        return;
    }
}
} // namespace
int main(int argc, char **argv) {
    if (argc != 4)
        return 2;
    int first = std::stoi(argv[1]), n = std::stoi(argv[2]);
    if (n <= 0 || first < 154880000 || first > 155031072 - n)
        return 2;
    std::ofstream out(argv[3], std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    for (int i = 0; i < n; i++)
        game(first + i, out);
    out.close();
}
