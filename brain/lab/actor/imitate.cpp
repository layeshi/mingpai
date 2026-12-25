#include "../../src/b15_legal.hpp"
#include "pool.hpp"
#include "practice.hpp"
#include "../cs_outcome.hpp"
#include <fstream>
#include <random>
using namespace mingju;
using namespace mingju::regional;
namespace {
struct DecisionRow {
    actor::Features x;
    array<float, 8> info;
};
void game(int seed, std::ofstream &out) {
    std::mt19937 gen(seed + 129897);
    int seat = seed % 4, teacher = gen() % 10;
    teacher = teacher < 2 ? 2 : teacher < 5 ? 3 : teacher < 7 ? 4 : 5;
    Seats policy{};
    policy[seat] = teacher;
    if (gen() % 2)
        policy[(seat + 1 + gen() % 3) % 4] = 1 + gen() % 5;
    regional::Table g(false, shuffleWall(108, seed));
    vector<DecisionRow> rows;
    while (!g.done()) {
        Replies r;
        for (int s = 0; s < 4; s++) {
            auto v = g.view(s);
            r[s] = actor::historical(v, policy[s]);
            if (s == seat && v.legal.size() > 1) {
                auto options = actor::Observation(v).choices();
                if (options.size() != v.legal.size())
                    throw std::logic_error("missing legal action");
                for (size_t j = 0; j < options.size(); j++) {
                    rows.push_back({options[j],
                                    {float(seed - 148000000), float(seat), float(teacher),
                                     float(options.size()), float(j), float(actor::kind(v.legal[j])),
                                     float(r[s] == v.legal[j]), float(v.left[0])}});
                }
            }
        }
        g.advance(r);
    }
    auto y = sampled::utility(g, seat);
    for (auto &row : rows) {
        out.write((const char *)row.x.data(), sizeof(row.x));
        out.write((const char *)row.info.data(), sizeof(row.info));
        out.write((const char *)y.data(), sizeof(y));
    }
}
} // namespace
int main(int argc, char **argv) {
    if (argc != 4)
        return 2;
    int first = std::stoi(argv[1]), n = std::stoi(argv[2]);
    if (first < 147950000 || n < 1 || first > 149000000 - n)
        return 2;
    std::ofstream out(argv[3], std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    for (int i = 0; i < n; i++)
        game(first + i, out);
    out.close();
}
