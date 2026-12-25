#include "../src/b15_claim_value.hpp"
#include "cs_chance.hpp"
#include "practice.hpp"
#include <fstream>
#include <random>
using namespace mingju;
using namespace mingju::regional;
using namespace mingju::regional::sampled;
struct Trial {
    claimvalue::Row x;
    Outcome other;
    Pair controls;
    int sign;
};
Outcome alternate(regional::Table g, Replies r, int seat, const string &op, Pair &adj) {
    r[seat] = op;
    g.advance(r);
    while (!g.done()) {
        observe(g, seat, adj);
        r = opponents(g, seat);
        r[seat] = balanceAction(g.view(seat), horizon::parent).action;
        g.advance(r);
    }
    return utility(g, seat);
}
void sample(int seed, std::ofstream &out) {
    int seat = seed % 4;
    std::mt19937 rng(seed + 9721);
    regional::Table g(false, shuffleWall(108, seed));
    Pair total{};
    vector<Trial> rows;
    while (!g.done()) {
        observe(g, seat, total);
        auto v = g.view(seat);
        auto r = opponents(g, seat);
        r[seat] = balanceAction(v, horizon::parent).action;
        if (rows.size() < 2 && claimvalue::eligible(v) && (v.left[0] < 20 || rng() % 100 < 55)) {
            bool pass = r[seat] == "PASS";
            auto plan = claimvalue::evaluate(v, r[seat]);
            if (seed < 137000000) {
                auto probe = g;
                auto a = r;
                a[seat] = plan.take;
                probe.advance(a);
                if (!probe.done() && probe.view(seat).phase == "DISCARD" &&
                    probe.view(seat).actor == seat) {
                    auto next = balanceAction(probe.view(seat), horizon::parent).action;
                    if (next != "PLAY " + code(plan.discard))
                        throw std::logic_error("incorrect post-call estimate");
                }
            }
            auto corrections = total;
            auto other = alternate(g, r, seat, pass ? plan.take : "PASS", corrections);
            rows.push_back({plan.x, other, corrections, pass ? 1 : -1});
        }
        g.advance(r);
    }
    auto result = utility(g, seat);
    for (auto &row : rows) {
        for (int k = 0; k < 8; k++) {
            row.other[k] = row.sign * (row.other[k] - result[k]);
            for (int j = 0; j < 2; j++)
                row.controls[j][k] = row.sign * (row.controls[j][k] - total[j][k]);
        }
        out.write((const char *)row.x.data(), sizeof(row.x));
        out.write((const char *)row.other.data(), sizeof(row.other));
        for (auto &adj : row.controls)
            out.write((const char *)adj.data(), sizeof(adj));
    }
}
int main(int argc, char **argv) {
    if (argc != 4)
        return 2;
    int first = std::stoi(argv[1]), n = std::stoi(argv[2]);
    if (first < 136950000 || n < 1 || first > 138000000 - n)
        return 2;
    std::ofstream out(argv[3], std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    for (int i = 0; i < n; i++)
        sample(first + i, out);
    out.close();
}
