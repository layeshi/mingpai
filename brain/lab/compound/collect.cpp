#include "inputs.hpp"
#include "../cs_chance.hpp"
#include "practice.hpp"
#include <fstream>
#include <chrono>
using namespace mingju;
using namespace mingju::regional;
namespace {
using Game = regional::Table;
using Clock = std::chrono::steady_clock;
struct Row {
    compound::Input x;
    array<float, 16> meta;
    sampled::Outcome y;
    sampled::Pair control;
};
static_assert(sizeof(Row) == 296 * sizeof(float));
void guard(Clock::time_point start) {
    if (Clock::now() - start >= std::chrono::milliseconds(500))
        throw std::runtime_error("decision timeout");
}
void finish(Game g, int seat, Row &row) {
    while (!g.done()) {
        sampled::observe(g, seat, row.control);
        auto start = Clock::now();
        auto r = sampled::opponents(g, seat);
        r[seat] = actor::historical(g.view(seat), 5);
        guard(start);
        g.advance(r);
    }
    row.y = sampled::utility(g, seat);
    row.meta[13] = g.scores()[seat];
}
void record(int seed, std::ofstream &out) {
    int seat = seed % 4;
    std::mt19937 gen(seed + 232379);
    int target = gen() % 4, step = 0;
    Game g(false, shuffleWall(108, seed));
    while (!g.done()) {
        auto start = Clock::now();
        auto v = g.view(seat);
        auto r = sampled::opponents(g, seat);
        auto base = r[seat] = actor::historical(v, 5);
        guard(start);
        if (!compound::eligible(v) || step++ != target) {
            g.advance(r);
            continue;
        }
        vector<Row> batch;
        for (size_t i = 0; i < v.legal.size(); i++) {
            auto &action = v.legal[i];
            auto h = g;
            r[seat] = action;
            h.advance(r);
            bool pass = action == "PASS";
            bool successful =
                !pass && !h.done() && h.view(seat).phase == "DISCARD" && h.view(seat).actor == seat;
            auto w = pass ? v : balance::width::postClaim(v, action);
            auto features = pass ? vector<compound::Input>{compound::pass(v)} : compound::after(w);
            if (successful) {
                auto u = h.view(seat);
                if (u.hand != w.hand || u.visible != w.visible || u.exposed != w.exposed ||
                    u.legal != w.legal || compound::after(u) != features)
                    throw std::logic_error("actual discard view differs");
            }
            Row stopped{};
            for (size_t j = 0; j < features.size(); j++) {
                Row row{};
                row.x = features[j];
                row.meta = {float(seed - 155050000),
                            float(seat),
                            float(target),
                            float(v.left[0]),
                            float(v.legal.size()),
                            float(i),
                            float(features.size()),
                            float(j),
                            float(actor::kind(action)),
                            float(action == base),
                            float(features[j][255]),
                            float(successful),
                            float(!successful && !pass),
                            0,
                            float(v.tile),
                            float(v.packs.size())};
                if (successful) {
                    auto q = h;
                    auto forced = sampled::opponents(q, seat);
                    forced[seat] = w.legal[j];
                    q.advance(forced);
                    finish(std::move(q), seat, row);
                } else if (j == 0) {
                    finish(h, seat, row);
                    stopped = row;
                } else {
                    row.y = stopped.y;
                    row.control = stopped.control;
                    row.meta[13] = stopped.meta[13];
                }
                batch.push_back(row);
            }
        }
        out.write(reinterpret_cast<const char *>(batch.data()), batch.size() * sizeof(Row));
        return;
    }
}
} // namespace
int main(int argc, char **argv) {
    if (argc != 4)
        return 2;
    int first = std::stoi(argv[1]), n = std::stoi(argv[2]);
    if (n <= 0 || first < 155050000 || first > 155092768 - n)
        return 2;
    std::ofstream out(argv[3], std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    for (int i = 0; i < n; i++)
        record(first + i, out);
    out.close();
}
