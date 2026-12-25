#include "../src/b15_declare.hpp"
#include "b15.hpp"
#include "practice.hpp"
#include "sc_chance.hpp"
#include <fstream>
#include <random>
using namespace mingju;
using namespace mingju::regional;
using Label = array<float, 10>;
constexpr Balance policy{4700, 100, 70, 350, 160, 4908, 6, 6, 0, 0,   0,   0,
                         6,    0,   0,  6,   0,   0,    0, 0, 0, 106, 100, 100};
Replies replies(const regional::Table &g, int seat) {
    Replies r;
    for (int j = 0; j < 4; j++) {
        auto v = g.view(j);
        r[j] = j == seat ? balanceAction(v, policy).action : choose(v, v.lack[j]).action;
    }
    return r;
}
Label run(regional::Table g, int seat, Replies r, const string &action, chance::Adjustment &corr) {
    r[seat] = action;
    g.advance(r);
    Label y{};
    bool forced = false;
    while (!g.done()) {
        chance::observe(g, seat, corr);
        auto v = g.view(seat);
        if (v.actor == seat && (v.phase == "DRAW" || v.phase == "DISCARD")) {
            int m = v.lack[seat];
            forced = false;
            for (int i = 9 * m; i < 9 * m + 9; i++)
                forced |= v.hand[i] > 0;
        }
        auto n = g.transfers().size();
        g.advance(replies(g, seat));
        for (auto j = n; j < g.transfers().size(); j++) {
            auto &p = g.transfers()[j];
            int delta = p.amount * ((p.to == seat) - (p.from == seat));
            if (p.reason == "GANG")
                y[6] += delta;
            if (p.reason == "CHECK")
                y[5] += delta;
            if (p.reason != "HU" && p.reason != "SELF" && p.reason != "ROB")
                continue;
            if (p.to == seat) {
                y[1] = 1;
                y[2] = p.amount >= 2;
                y[7] = p.reason == "SELF";
            }
            if (p.from == seat && p.reason != "SELF") {
                if (!y[3])
                    y[8] = forced;
                y[3] = 1;
                y[4] += p.amount;
                y[9] += forced * p.amount;
            }
        }
    }
    y[0] = g.scores()[seat];
    return y;
}
void sample(int seed, std::ofstream &out) {
    int seat = seed % 4;
    auto wall = shuffleWall(108, seed);
    regional::Table g(true, wall);
    auto first = replies(g, seat);
    g.advance(first);
    auto v = g.view(seat);
    auto r = replies(g, seat);
    vector<std::pair<gift::Declaration, string>> list;
    for (auto &op : v.legal)
        list.emplace_back(gift::declaration(v, op), op);
    std::stable_sort(list.begin(), list.end(),
                     [](auto &x, auto &y) { return x.first[184] > y.first[184]; });
    if (list.front().second != r[seat])
        throw std::logic_error("changed declaration");
    if (seed < 127000000) {
        // Keep only this seat and the upstream donor's original hands fixed.
        vector<int> indices;
        for (int i = 0; i < 108; i++) {
            int owner = (107 - i) / 13;
            if (owner != seat && owner != (seat + 3) % 4)
                indices.push_back(i);
        }
        for (int i = 0; i < int(indices.size() / 2); i++)
            std::swap(wall[indices[i]], wall[indices[indices.size() - 1 - i]]);
        regional::Table h(true, wall);
        auto alt = replies(h, seat);
        if (alt[seat] != first[seat])
            throw std::logic_error("changed swap");
        h.advance(alt);
        auto u = h.view(seat);
        for (auto &[x, op] : list)
            if (x != gift::declaration(u, op))
                throw std::logic_error("hidden tiles");
    }
    std::mt19937 rng(seed + 1951);
    if (list[0].first[184] - list[1].first[184] > 1.f && rng() % 12 && seed >= 127000000)
        return;
    chance::Adjustment a{}, b{};
    auto y = run(g, seat, r, list[0].second, a);
    auto z = run(g, seat, r, list[1].second, b);
    auto x = list[0].first;
    for (size_t i = 0; i < x.size(); ++i)
        x[i] -= list[1].first[i];
    for (size_t i = 0; i < y.size(); ++i)
        y[i] -= z[i];
    out.write((const char *)x.data(), sizeof(x));
    out.write((const char *)y.data(), sizeof(y));
    for (int j = 0; j < 3; j++) {
        for (int k = 0; k < 8; k++)
            a[j][k] -= b[j][k];
        out.write((const char *)a[j].data(), sizeof(a[j]));
    }
}
int main(int argc, char **argv) {
    if (argc != 4)
        return 2;
    int first = std::stoi(argv[1]), count = std::stoi(argv[2]);
    if (first < 126900000 || count < 1 || first > 128000000 - count)
        return 2;
    std::ofstream out(argv[3], std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    for (int i = 0; i < count; i++)
        sample(first + i, out);
    out.close();
}
