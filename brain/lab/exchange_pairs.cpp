#include "../src/b15_exchange.hpp"
#include "b12.hpp"
#include "b14.hpp"
#include "practice.hpp"
#include <fstream>
#include <random>
using namespace mingju;
using namespace mingju::regional;
using Y = std::array<float, 8>;
Replies moves(const regional::Table &g, int seat) {
    Replies r;
    for (int s = 0; s < 4; s++) {
        auto v = g.view(s);
        r[s] = s == seat ? b14(v).action : choose(v, v.lack[s]).action;
    }
    return r;
}
Y finish(regional::Table g, int seat, Replies a, const string &op) {
    a[seat] = op;
    g.advance(a);
    while (!g.done())
        g.advance(moves(g, seat));
    Y y{};
    y[0] = g.scores()[seat];
    for (auto &p : g.transfers()) {
        if (p.reason == "GANG")
            y[6] += ((p.to == seat) - (p.from == seat)) * p.amount;
        if (p.reason == "CHECK")
            y[5] += ((p.to == seat) - (p.from == seat)) * p.amount;
        if (p.reason != "HU" && p.reason != "SELF" && p.reason != "ROB")
            continue;
        if (p.to == seat) {
            y[1] = 1;
            y[2] = p.amount >= 2;
            y[7] = p.reason == "SELF";
        }
        if (p.from == seat && p.reason != "SELF") {
            y[3] = 1;
            y[4] += p.amount;
        }
    }
    return y;
}
void sample(int seed, std::ofstream &out, bool swap) {
    std::mt19937 rng(seed + 52130);
    int seat = seed % 4;
    regional::Table g(true, shuffleWall(108, seed));
    auto a = moves(g, seat);
    if (!swap) {
        if (rng() % 3 == 0) {
            auto v = g.view(seat);
            a[seat] = v.legal[rng() % v.legal.size()];
        }
        g.advance(a);
        a = moves(g, seat);
    }
    auto v = g.view(seat);
    vector<std::pair<float, string>> candidates;
    for (auto &op : v.legal) {
        auto x = balance::opening(v, op);
        auto y = swap ? infer<8>(x, exchange::scSwap) : infer<8>(x, exchange::scLack);
        candidates.emplace_back(5 * y[7] + y[0] + .5f * y[1] - 2 * y[5], op);
    }
    std::sort(candidates.rbegin(), candidates.rend());
    auto pick = candidates.front().second;
    if (rng() % 3 == 0)
        pick = a[seat];
    auto other = candidates[1 + rng() % (candidates.size() - 1)].second;
    if (rng() % 3 == 0)
        other = a[seat];
    if (rng() % 3 == 0)
        for (auto &z : candidates)
            if (z.second[5] != pick[5]) {
                other = z.second;
                break;
            }
    if (other == pick)
        other = candidates[pick == candidates[0].second].second;
    auto x = exchange::encode(v, pick), z = exchange::encode(v, other);
    auto y = finish(g, seat, a, pick), q = finish(g, seat, a, other);
    out.write((const char *)x.data(), sizeof(x));
    out.write((const char *)z.data(), sizeof(z));
    out.write((const char *)y.data(), sizeof(y));
    out.write((const char *)q.data(), sizeof(q));
}
int main(int argc, char **argv) {
    if (argc != 5)
        return 2;
    std::ofstream out(argv[4], std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    int first = std::stoi(argv[2]), n = std::stoi(argv[3]);
    for (int i = first; i < first + n; i++)
        sample(i, out, string(argv[1]) == "swap");
    out.close();
}
