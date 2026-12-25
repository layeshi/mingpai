#include "../src/b15_gift.hpp"
#include "b15.hpp"
#include "b14.hpp"
#include "practice.hpp"
#include <random>
#include <fstream>
using namespace mingju;
using namespace mingju::regional;
using Y = array<float, 8>;
constexpr Balance old{100, 100, 70, 350, 160};
Replies replies(const regional::Table &g, int seat) {
    Replies a;
    for (int j = 0; j < 4; j++)
        if (j != seat) {
            auto v = g.view(j);
            a[j] = choose(v, v.lack[j]).action;
        }
    return a;
}
Y finish(regional::Table g, int seat, Replies a, const string &op, bool check) {
    a[seat] = op;
    g.advance(a);
    auto v = g.view(seat);
    a = replies(g, seat);
    a[seat] = gift::declare(v);
    if (check && a[seat] != balanceAction(v, old).action)
        throw std::logic_error("declaration changed");
    g.advance(a);
    while (!g.done()) {
        a = replies(g, seat);
        a[seat] = b14(g.view(seat)).action;
        g.advance(a);
    }
    int next = (seat + 1) % 4;
    Y y{};
    y[0] = g.scores()[seat];
    y[7] = g.scores()[next] / 4.f;
    for (auto &p : g.transfers()) {
        if (p.reason != "HU" && p.reason != "ROB" && p.reason != "SELF")
            continue;
        if (p.to == seat) {
            y[1] = 1;
            y[2] = p.amount >= 2;
        }
        if (p.from == seat && p.reason != "SELF") {
            y[3] = 1;
            y[4] += p.amount;
        }
        if (p.to == next) {
            y[5] = 1;
            y[6] = p.amount >= 2;
        }
    }
    return y;
}
struct Offer {
    string op;
    gift::Input x;
    float score;
};
void collect(int seed, std::ofstream &out) {
    std::mt19937 rng(seed + 613);
    int seat = seed % 4;
    regional::Table g(true, shuffleWall(108, seed));
    auto v = g.view(seat);
    vector<Offer> offers;
    for (auto &op : v.legal) {
        Offer o{op, {}, 0};
        o.score = gift::score(v, op, &o.x);
        offers.push_back(o);
    }
    std::stable_sort(offers.begin(), offers.end(), [](auto &a, auto &b) { return a.score > b.score; });
    if (offers.size() < 2)
        throw std::logic_error("no alternative");
    auto &leader = offers.front();
    bool check = seed < 119000000;
    if (check && leader.op != balanceAction(v, old).action)
        throw std::logic_error("old exchange changed");
    int alt = 1, mode = rng() % 8;
    if (mode == 0)
        alt = 1 + rng() % std::min<int>(offers.size() - 1, 5);
    if (mode == 1)
        for (int i = 1; i < int(offers.size()); i++)
            if (offers[i].op[5] != leader.op[5]) {
                alt = i;
                break;
            }
    if (mode >= 2 && mode <= 5) {
        float best = -1e9f;
        for (int i = 1; i < int(offers.size()); i++) {
            auto &x = offers[i].x;
            float u = offers[i].score;
            if (mode == 2)
                u -= 3 * x[179];
            if (mode == 3)
                u += 3 * x[178];
            if (mode == 4)
                u = x[176];
            if (mode == 5)
                u += 1.5f * x[177] - x[180];
            if (u > best) {
                alt = i;
                best = u;
            }
        }
    }
    auto a = replies(g, seat);
    auto &other = offers[alt];
    auto y = finish(g, seat, a, leader.op, check), z = finish(g, seat, a, other.op, check);
    for (auto *x : {&leader.x, &other.x})
        out.write((const char *)x->data(), sizeof(*x));
    for (auto *q : {&y, &z})
        out.write((const char *)q->data(), sizeof(*q));
}
int main(int argc, char **argv) {
    if (argc != 4)
        return 2;
    int first = std::stoi(argv[1]), count = std::stoi(argv[2]);
    if (first < 118900000 || count < 1 || first > 120000000 - count)
        return 2;
    std::ofstream out(argv[3], std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    for (int i = first; i < first + count; i++)
        collect(i, out);
}
