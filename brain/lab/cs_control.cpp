// Estimates of chance variation are labels computed after a decision. No
// opponent snapshot or residual count is passed to a player function.
#include "../src/b15_expert_rank.hpp"
#include "cs_chance.hpp"
#include "practice.hpp"
#include <fstream>
#include <random>
using namespace mingju;
using namespace mingju::regional;
using namespace mingju::regional::sampled;
namespace expert = mingju::regional::balance::experts;
Balance mode(int code, int share, int win, int high, int risk) {
    Balance w{6, share, win, high, risk, 15};
    w[23] = code;
    return w;
}
const vector<Balance> policies{mode(431, 100, 55, 180, 220),
                               mode(433, 85, 90, 260, 300),
                               mode(456, 100, 60, 185, 215),
                               mode(461, 85, 40, 100, 120),
                               mode(431, 100, 105, 365, 155),
                               mode(431, 95, 48, 110, 365),
                               Balance{6,  49, -10, 23, 64, 96,  3,  47,  -102, -26, 0,  3,
                                       -8, 4,  -4,  38, 9,  -34, -3, -86, -4,   -5,  52, 441}};
struct Trial {
    expert::Input diff;
    Outcome alt;
    Pair corrections;
};
Outcome alternative(regional::Table g, Replies r, int seat, const string &op, Pair &acc) {
    r[seat] = op;
    g.advance(r);
    while (!g.done()) {
        observe(g, seat, acc);
        r = opponents(g, seat);
        r[seat] = balanceAction(g.view(seat), policies[0]).action;
        g.advance(r);
    }
    return utility(g, seat);
}
void sample(int seed, std::ofstream &out) {
    int seat = seed % 4;
    std::mt19937 rng(seed + 7789);
    regional::Table g(false, shuffleWall(108, seed));
    vector<Trial> trials;
    Pair total{};
    while (!g.done()) {
        observe(g, seat, total);
        auto v = g.view(seat);
        auto r = opponents(g, seat);
        if (v.legal.size() > 1 && trials.size() < 2 && v.phase != "START" && v.left[0] > 0) {
            vector<expert::Input> chosen(policies.size());
            auto moves = expert::rank(v, policies, nullptr, &chosen);
            r[seat] = moves[0];
            if (seed < 124000000)
                for (size_t i = 0; i < moves.size(); i++) {
                    if (moves[i] != balanceAction(v, policies[i]).action)
                        throw std::logic_error("expert mismatch");
                }
            vector<int> ids;
            for (int j = 1; j < int(moves.size()); j++)
                if (moves[j] != moves[0])
                    ids.push_back(j);
            if (ids.size() && rng() % 100 < 70) {
                int j = ids[rng() % ids.size()];
                Trial trial{};
                trial.corrections = total;
                for (int k = 0; k < 256; k++)
                    trial.diff[k] = chosen[0][k] - chosen[j][k];
                trial.alt = alternative(g, r, seat, moves[j], trial.corrections);
                trials.push_back(trial);
            }
        } else
            r[seat] = balanceAction(v, policies[0]).action;
        g.advance(r);
    }
    auto main = utility(g, seat);
    for (auto &p : trials) {
        for (int j = 0; j < 8; j++) {
            p.alt[j] = main[j] - p.alt[j];
            for (int k = 0; k < 2; k++)
                p.corrections[k][j] = total[k][j] - p.corrections[k][j];
        }
        out.write((const char *)p.diff.data(), sizeof(p.diff));
        out.write((const char *)p.alt.data(), sizeof(p.alt));
        for (auto &z : p.corrections)
            out.write((const char *)z.data(), sizeof(z));
    }
}
int main(int argc, char **argv) {
    if (argc != 4)
        return 2;
    int first = std::stoi(argv[1]), count = std::stoi(argv[2]);
    if (first < 123900000 || count < 1 || first > 125000000 - count)
        return 2;
    std::ofstream out(argv[3], std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    for (int i = first; i < first + count; i++)
        sample(i, out);
    out.close();
}
