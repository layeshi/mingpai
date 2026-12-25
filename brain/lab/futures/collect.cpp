// Training only. Each action is evaluated on the same four continuations.
#include "../actor/returns.hpp"
#include "practice.hpp"
#include "reshuffle.hpp"
#include <fstream>
using namespace mingju;
using namespace mingju::regional;
namespace {
using Game = regional::Table;
struct Row {
    actor::Features x;
    array<float, 12> meta;
    array<actor::Events, 4> outcomes;
    array<float, 4> net;
};
static_assert(sizeof(Row) == 272 * sizeof(float));

void record(int seed, std::ofstream &out) {
    std::mt19937 gen(seed + 399117);
    int target = gen() % 12, seat = seed % 4, step = 0;
    auto wall = shuffleWall(108, seed);
    Game g(false, wall);
    auto policy = actor::lineup(seed);
    vector<Replies> prefix;
    while (!g.done()) {
        auto v = g.view(seat);
        auto r = actor::responses(g, policy);
        if (v.phase != "START" && v.legal.size() > 1 && step++ == target) {
            auto x = actor::Observation(v).choices();
            vector<Row> rows(x.size());
            for (size_t i = 0; i < x.size(); i++) {
                auto &a = rows[i];
                a.x = x[i];
                a.meta = {float(seed - 154100000), float(seat), float(target), float(v.left[0]),
                          float(x.size()), float(i), float(v.legal[i] == r[seat]),
                          float(actor::kind(v.legal[i])), float(policy[(seat + 1) % 4]),
                          float(policy[(seat + 2) % 4]), float(policy[(seat + 3) % 4]),
                          float(v.fan.total)};
            }
            for (int k = 0; k < 4; k++) {
                Game h = k == 0 ? g : training::replicate(g, wall, prefix, gen);
                if (k && (actor::Observation(h.view(seat)).choices() != x ||
                          actor::responses(h, policy) != r))
                    throw std::logic_error("inconsistent observation");
                for (size_t i = 0; i < x.size(); i++) {
                    auto q = h;
                    auto first = r;
                    first[seat] = v.legal[i];
                    q.advance(first);
                    while (!q.done())
                        q.advance(actor::responses(q, policy));
                    rows[i].outcomes[k] = actor::classify(q, seat);
                    rows[i].net[k] = q.scores()[seat];
                }
            }
            out.write(reinterpret_cast<const char *>(rows.data()), rows.size() * sizeof(Row));
            return;
        }
        prefix.push_back(r);
        g.advance(r);
    }
}
} // namespace
int main(int argc, char **argv) {
    if (argc != 4)
        return 2;
    int first = std::stoi(argv[1]), n = std::stoi(argv[2]);
    if (first < 154100000 || n <= 0 || n > 154200000 - first)
        return 2;
    std::ofstream out(argv[3], std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    for (int i = 0; i < n; i++)
        record(first + i, out);
    out.close();
}
