// Select comparable actions before any reply and evaluate both to settlement.
#include "../src/b15_opportunity.hpp"
#include "cs_chance.hpp"
#include "practice.hpp"
#include <random>
#include <fstream>
using namespace mingju;
using namespace mingju::regional;
using namespace mingju::regional::sampled;
using namespace mingju::regional::waits;
constexpr Balance anchor() {
    Balance w{6, 100, 55, 180, 220, 15};
    w[23] = 431;
    return w;
}
struct Trial {
    Row x;
    Outcome alt;
    Pair correction;
};
Outcome alternate(regional::Table g, Replies r, int seat, const string &op, Pair &acc) {
    r[seat] = op;
    g.advance(r);
    while (!g.done()) {
        observe(g, seat, acc);
        r = opponents(g, seat);
        r[seat] = balanceAction(g.view(seat), anchor()).action;
        g.advance(r);
    }
    return utility(g, seat);
}
void sample(int seed, std::ofstream &out) {
    int seat = seed % 4;
    std::mt19937 rng(seed + 124);
    regional::Table g(false, shuffleWall(108, seed));
    vector<Trial> trials;
    Pair total{};
    while (!g.done()) {
        observe(g, seat, total);
        auto v = g.view(seat);
        auto r = opponents(g, seat);
        if (v.legal.size() > 1 && v.phase != "START" && v.left[0] > 0 && trials.size() < 3) {
            auto list = ex::options(v);
            if (list.empty())
                r[seat] = b14(v).action;
            else {
                auto ids = supported(list);
                auto &top = list[ids[0]];
                r[seat] = top.action;
                vector<int> alts;
                for (int i : ids)
                    if (list[i].action != top.action)
                        alts.push_back(i);
                bool explore = alts.empty() || rng() % 4 == 0;
                if (explore) {
                    int second = -1;
                    for (int i = 0; i < int(list.size()); i++)
                        if (list[i].action != top.action &&
                            (second < 0 || teacher(list[i]) > teacher(list[second])))
                            second = i;
                    if (second >= 0 && teacher(list[second]) > teacher(top) - .48f)
                        alts.push_back(second);
                }
                if (!alts.empty() && rng() % 100 < (explore ? 22 : 66)) {
                    auto &other = list[alts[rng() % alts.size()]];
                    plans::Supply pool(v);
                    Trial trial{describe(v, top, pool), {}, total};
                    auto z = describe(v, other, pool);
                    for (int k = 0; k < 128; k++)
                        trial.x[k] -= z[k];
                    trial.alt = alternate(g, r, seat, other.action, trial.correction);
                    trials.push_back(trial);
                }
            }
            if (seed < 126000000 && r[seat] != balanceAction(v, anchor()).action)
                throw std::logic_error("teacher changed");
        } else
            r[seat] = balanceAction(v, anchor()).action;
        g.advance(r);
    }
    auto y = utility(g, seat);
    for (auto &t : trials) {
        for (int j = 0; j < 8; j++) {
            t.alt[j] = y[j] - t.alt[j];
            for (int k = 0; k < 2; k++)
                t.correction[k][j] = total[k][j] - t.correction[k][j];
        }
        out.write((const char *)t.x.data(), sizeof(t.x));
        out.write((const char *)t.alt.data(), sizeof(t.alt));
        for (auto &z : t.correction)
            out.write((const char *)z.data(), sizeof(z));
    }
}
int main(int argc, char **argv) {
    if (argc != 4)
        return 2;
    int first = std::stoi(argv[1]), n = std::stoi(argv[2]);
    if (first < 125900000 || n <= 0 || first > 127000000 - n)
        return 2;
    std::ofstream out(argv[3], std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    for (int i = first; i < first + n; i++)
        sample(i, out);
    out.close();
}
