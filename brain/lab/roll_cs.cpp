#include "cs_outcome.hpp"
#include "../src/b15_roll.hpp"
#include "b14.hpp"
#include "b15_cs.hpp"
#include "practice.hpp"
#include "regional.hpp"
#include <fstream>
#include <random>
using Candidate = mingju::regional::balance::Choice;
using namespace mingju;
using namespace mingju::regional;
using namespace mingju::regional::sampled;
struct Trial {
    balance::Roll delta;
    Outcome alt;
};
Outcome finish(regional::Table g, Replies a, int seat, const Candidate &o) {
    a[seat] = o.action;
    g.advance(a);
    while (!g.done()) {
        auto v = g.view(seat);
        auto moves = opponents(g, seat);
        moves[seat] = b14(v).action;
        g.advance(moves);
    }
    return utility(g, seat);
}
void collect(int seed, std::ofstream &out) {
    int seat = seed % 4;
    std::mt19937 rng(seed + 71194);
    regional::Table g(false, shuffleWall(108, seed));
    vector<Trial> trials;
    while (!g.done()) {
        auto a = opponents(g, seat);
        auto v = g.view(seat);
        // Randomize treatment opportunities before observing the subsequent play.
        bool probe = trials.size() < 4 && v.legal.size() > 1 && v.phase != "START" &&
                     (rng() % 100 < (v.actor == seat ? 19 : 34));
        if (probe) {
            auto choices = balance::shortlist(v, 6);
            if (choices.size() > 1 && v.left[0] > 1) {
                int first = 0;
                for (int j = 1; j < int(choices.size()) && j < 6; j++) {
                    if (choices[j].x[204] < choices[0].x[204] - .5f)
                        break;
                    if (choices[j].prior > choices[first].prior)
                        first = j;
                }
                a[seat] = choices[first].action;
                int k = -1, mode = rng() % 5;
                float best = -1e9f;
                for (int i = 0; i < int(choices.size()); i++) {
                    auto &o = choices[i];
                    auto &x = o.x;
                    if (o.action == a[seat])
                        continue;
                    float val = o.prior;
                    if (mode == 1)
                        val += 2 * x[161] - .08f * x[189];
                    if (mode == 2)
                        val += .75f * x[160] - 1.8f * x[180];
                    if (mode == 3)
                        val -= 3 * x[180] + 5 * x[181];
                    if (mode == 4)
                        val += .15f * x[190] - .07f * x[189] + 3 * x[166];
                    if (val > best) {
                        best = val;
                        k = i;
                    }
                }
                if (k >= 0 && (choices[first].prior - choices[k].prior < .6f || rng() % 6 == 0)) {
                    plans::Supply pool(v);
                    auto x = balance::routeProfile(v, choices[first], pool);
                    auto z = balance::routeProfile(v, choices[k], pool);
                    for (size_t j = 0; j < x.size(); j++)
                        x[j] -= z[j];
                    trials.push_back({x, finish(g, a, seat, choices[k])});
                }
            }
        }
        if (a[seat].empty())
            a[seat] = b14(v).action;
        g.advance(a);
    }
    auto main = utility(g, seat);
    for (auto &trial : trials) {
        for (int i = 0; i < 8; i++)
            trial.alt[i] = main[i] - trial.alt[i];
        out.write((const char *)trial.delta.data(), sizeof(trial.delta));
        out.write((const char *)trial.alt.data(), sizeof(trial.alt));
    }
}
int main(int argc, char **argv) {
    if (argc != 4)
        return 2;
    int first = std::stoi(argv[1]), n = std::stoi(argv[2]);
    std::ofstream out(argv[3], std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    for (int j = first; j < first + n; j++)
        collect(j, out);
    out.close();
}
