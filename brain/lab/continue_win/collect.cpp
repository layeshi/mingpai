#include "../actor/returns.hpp"
#include "../futures/reshuffle.hpp"
#include "input.hpp"
#include "practice.hpp"
#include <fstream>
using namespace mingju;
using namespace mingju::regional;
namespace {
struct Outcome {
    sampled::Outcome events;
    float score;
};
struct Row {
    later::Input x;
    array<float, 8> meta;
    array<array<Outcome, 2>, 4> trials;
};
static_assert(sizeof(Row) == 368 * sizeof(float));
Replies actions(const regional::Table &g, int seat) {
    auto r = sampled::opponents(g, seat);
    auto v = g.view(seat);
    r[seat] = v.legal.size() == 1 ? v.legal.front() : balanceAction(v, later::fixed).action;
    return r;
}
void record(int seed, std::ofstream &out) {
    int seat = seed % 4;
    std::mt19937 gen(seed + 882371);
    auto wall = shuffleWall(108, seed);
    regional::Table g(false, wall);
    vector<Replies> prefix;
    while (!g.done()) {
        auto r = actions(g, seat);
        auto v = g.view(seat);
        if (!accept::offered(v)) {
            prefix.push_back(r);
            g.advance(r);
            continue;
        }
        Row row{};
        row.x = later::encode(v);
        row.meta = {float(seed - 154340000), float(seat),          float(v.actor),
                    float(v.fan.total),      float(v.left[0]),     float(actor::kind(r[seat])),
                    float(v.tile),           float(v.legal.size())};
        for (int k = 0; k < 4; k++) {
            auto h = k ? training::replicate(g, wall, prefix, gen) : g;
            if (k && (later::encode(h.view(seat)) != row.x || actions(h, seat) != r))
                throw std::logic_error("past decision differs");
            for (int j = 0; j < 2; j++) {
                auto q = h;
                auto first = r;
                first[seat] = j ? "PASS" : "HU";
                q.advance(first);
                if (!j && !q.done())
                    throw std::logic_error("failed to settle immediate win");
                while (!q.done())
                    q.advance(actions(q, seat));
                row.trials[k][j] = {sampled::utility(q, seat), float(q.scores()[seat])};
            }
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
    if (n <= 0 || first < 154340000 || first > 154458304 - n)
        return 2;
    std::ofstream out(argv[3], std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    for (int i = 0; i < n; i++)
        record(first + i, out);
    out.close();
}
