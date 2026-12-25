#include "../src/b15_mates.hpp"
#include "b13.hpp"
#include "cs_outcome.hpp"
#include "practice.hpp"
#include <fstream>
#include <random>
using namespace mingju;
using namespace mingju::regional;
using namespace mingju::regional::sampled;
string retain(View v, int target) {
    auto &a = v.legal;
    a.erase(std::remove_if(
                a.begin(), a.end(),
                [&](auto &op) { return op.find("PLAY ") != 0 || parse(op.substr(5)) == target; }),
            a.end());
    if (a.empty())
        throw std::logic_error("no legal discard while holding");
    return b13(v).action;
}
Outcome opportunities(regional::Table g, int seat, int target, Replies r) {
    auto v = g.view(seat);
    r[seat] = retain(v, target);
    g.advance(r);
    int draws = 0, first = 0;
    bool natural = false, claim = false;
    while (!g.done()) {
        auto u = g.view(seat);
        auto a = opponents(g, seat);
        a[seat] = "PASS";
        if (u.actor == seat && u.phase == "DRAW") {
            ++draws;
            if (u.tile == target) {
                if (!first)
                    first = draws;
                if (u.hand[target] >= 3) {
                    natural = true;
                    break;
                }
                // Four exposed sets leave room for an eye only. Drawing its mate completes the trial.
                if (u.packs.size() == 4 && u.hand[target] == 2)
                    break;
                a[seat] = retain(u, target);
            } else
                a[seat] = "PLAY " + code(u.tile);
        } else if (u.phase == "PLAY" && u.actor != seat && u.tile == target &&
                   std::find(u.legal.begin(), u.legal.end(), "PENG") != u.legal.end()) {
            a[seat] = "PENG";
        }
        g.advance(a);
        if (a[seat] == "PENG" && !g.done()) {
            auto after = g.view(seat);
            if (after.actor == seat && after.phase == "DISCARD") {
                claim = true;
                break;
            }
        }
    }
    bool complete = natural || claim;
    return {float(first != 0),
            float(complete),
            float(natural),
            float(claim),
            float(first && first <= 3),
            float(complete && draws <= 4),
            float(complete) / (1 + .3f * draws),
            float(first > 0) / (1 + .3f * first)};
}
void sample(int seed, std::ofstream &out) {
    int seat = seed % 4, recorded = 0;
    std::mt19937 rng(seed + 3125);
    regional::Table g(false, shuffleWall(108, seed));
    while (!g.done() && recorded < 2) {
        auto v = g.view(seat);
        auto r = opponents(g, seat);
        r[seat] = b13(v).action;
        if (v.actor == seat && r[seat].find("PLAY ") == 0 && v.left[0] > 0 && v.legal.size() > 1 &&
            rng() % 100 < 22) {
            vector<int> ids;
            for (int t = 0; t < 27; t++)
                if (v.hand[t] && v.hand[t] <= 2 && v.hand[t] + v.visible[t] < 4 &&
                    std::any_of(
                        v.legal.begin(), v.legal.end(),
                        [&](auto &op) { return op.find("PLAY ") == 0 && parse(op.substr(5)) != t; }))
                    ids.push_back(t);
            if (!ids.empty()) {
                mates::State state(v);
                for (int i = 0; i < 2 && !ids.empty(); i++) {
                    size_t j = rng() % ids.size();
                    int t = ids[j];
                    ids.erase(ids.begin() + j);
                    auto x = state.encode(v, t);
                    auto y = opportunities(g, seat, t, r);
                    out.write((const char *)x.data(), sizeof(x));
                    out.write((const char *)y.data(), sizeof(y));
                }
                ++recorded;
            }
        }
        g.advance(r);
    }
}
int main(int argc, char **argv) {
    if (argc != 4)
        return 2;
    int first = std::stoi(argv[1]), n = std::stoi(argv[2]);
    if (first < 139950000 || n < 1 || first > 141000000 - n)
        return 2;
    std::ofstream out(argv[3], std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    for (int i = 0; i < n; i++)
        sample(first + i, out);
    out.close();
}
