// Estimates of chance variation are labels computed after a decision. No
// opponent snapshot or residual count is passed to a player function.
#include "../src/b15_pursuit.hpp"
#include "cs_chance.hpp"
#include "practice.hpp"
#include <fstream>
#include <random>
using namespace mingju;
using namespace mingju::regional;
using namespace mingju::regional::sampled;
namespace expert = mingju::regional::balance::experts;
namespace pursuit = mingju::regional::balance::pursuit;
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
        r[seat] = balanceAction(g.view(seat), pursuit::regular).action;
        g.advance(r);
    }
    return utility(g, seat);
}
void sample(int seed, std::ofstream &out) {
    int seat = seed % 4;
    regional::Table g(false, shuffleWall(108, seed));
    vector<Trial> trials;
    Pair total{};
    while (!g.done()) {
        observe(g, seat, total);
        auto v = g.view(seat);
        auto r = opponents(g, seat);
        if (v.legal.size() > 1 && trials.size() < 3 && v.phase != "START" && v.left[0] > 0) {
            auto option = pursuit::assess(v);
            r[seat] = option.regularMove;
            if (seed < 129000000 && (option.regularMove != balanceAction(v, pursuit::regular).action ||
                                     option.extraMove != balanceAction(v, pursuit::ambitious).action))
                throw std::logic_error("pursuit policy mismatch");
            if (option.extraMove != option.regularMove) {
                Trial trial{};
                trial.corrections = total;
                trial.diff = option.x;
                trial.alt = alternative(g, r, seat, option.extraMove, trial.corrections);
                trials.push_back(trial);
            }
        } else
            r[seat] = balanceAction(v, pursuit::regular).action;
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
    if (first < 128900000 || count < 1 || first > 130000000 - count)
        return 2;
    std::ofstream out(argv[3], std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    for (int i = first; i < first + count; i++)
        sample(i, out);
    out.close();
}
