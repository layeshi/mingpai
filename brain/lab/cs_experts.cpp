#include "../src/b15_experts.hpp"
#include "cs_outcome.hpp"
#include "practice.hpp"
#include <fstream>
#include <random>
using namespace mingju;
using namespace mingju::regional;
using namespace mingju::regional::sampled;
namespace experts = mingju::regional::balance::experts;
struct Branch {
    experts::Input delta;
    Outcome alternative;
};
Outcome finish(regional::Table g, Replies r, int seat, const string &other) {
    r[seat] = other;
    g.advance(r);
    while (!g.done()) {
        auto a = opponents(g, seat);
        a[seat] = experts::play(g.view(seat));
        g.advance(a);
    }
    return utility(g, seat);
}
void collect(int seed, std::ofstream &out) {
    int seat = seed % 4;
    std::mt19937 rng(seed + 6007);
    regional::Table g(false, shuffleWall(108, seed));
    vector<Branch> samples;
    while (!g.done()) {
        auto v = g.view(seat);
        auto a = opponents(g, seat);
        if (v.legal.size() == 1)
            a[seat] = v.legal.front();
        else {
            auto options = experts::options(v);
            if (options.empty())
                a[seat] = b14(v).action;
            else {
                int k = experts::pick(options, 161);
                a[seat] = options[k].action;
                if (samples.size() < 2 && v.left[0] > 0) {
                    vector<int> other;
                    for (int i : {0, 160, 162, 163, 164, 165}) {
                        int j = experts::pick(options, i);
                        if (options[j].action != a[seat])
                            other.push_back(j);
                    }
                    if (!other.empty() && rng() % 100 < 60) {
                        int j = other[rng() % other.size()];
                        auto x = options[k].x;
                        for (size_t i = 0; i < x.size(); i++)
                            x[i] -= options[j].x[i];
                        samples.push_back({x, finish(g, a, seat, options[j].action)});
                    }
                }
            }
            if (seed < 118000000) {
                Balance w{6, 100};
                w[23] = 412;
                if (a[seat] != balanceAction(v, w).action)
                    throw std::logic_error("changed teacher");
            }
        }
        g.advance(a);
    }
    auto y = utility(g, seat);
    for (auto &s : samples) {
        for (int k = 0; k < 8; k++)
            s.alternative[k] = y[k] - s.alternative[k];
        out.write((const char *)s.delta.data(), sizeof(s.delta));
        out.write((const char *)s.alternative.data(), sizeof(s.alternative));
    }
}
int main(int argc, char **argv) {
    if (argc != 4)
        return 2;
    int first = std::stoi(argv[1]), count = std::stoi(argv[2]);
    if (first < 117900000 || count <= 0 || first > 119000000 - count)
        return 2;
    std::ofstream out(argv[3], std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    for (int i = first; i < first + count; i++)
        collect(i, out);
}
