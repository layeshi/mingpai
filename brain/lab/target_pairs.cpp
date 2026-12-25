#include "../src/b15_target_choice.hpp"
#include "cs_chance.hpp"
#include "practice.hpp"
#include <fstream>
#include <random>
using namespace mingju;
using namespace mingju::regional;
using namespace mingju::regional::sampled;
struct Record {
    targets::Row x;
    Outcome result;
    Pair control;
};
Outcome follow(regional::Table g, Replies r, int seat, const string &action, Pair &adj) {
    r[seat] = action;
    g.advance(r);
    while (!g.done()) {
        observe(g, seat, adj);
        auto reply = opponents(g, seat);
        reply[seat] = balanceAction(g.view(seat), targets::original).action;
        g.advance(reply);
    }
    return utility(g, seat);
}
void collect(int seed, std::ofstream &out) {
    std::mt19937 rng(seed + 7613);
    int seat = seed % 4;
    regional::Table g(false, shuffleWall(108, seed));
    vector<Record> batch;
    Pair total{};
    while (!g.done()) {
        observe(g, seat, total);
        auto v = g.view(seat);
        auto r = opponents(g, seat);
        if (v.legal.size() >= 2 && v.phase != "START" && !v.fan.total && batch.size() < 3 &&
            v.left[0] > 0) {
            auto list = targets::assess(v);
            r[seat] = list.empty() ? b14(v).action : list.front().action;
            if (seed < 135000000 && r[seat] != balanceAction(v, targets::original).action)
                throw std::logic_error("different policy");
            auto alt = targets::choices(list);
            if (!alt.empty() && (rng() % 100 < (v.left[0] < 24 ? 92 : 69))) {
                auto &b = list.at(alt[rng() % alt.size()]);
                auto x = targets::difference(v, list.front(), b);
                auto control = total;
                auto y = follow(g, r, seat, b.action, control);
                batch.push_back({x, y, control});
            }
        } else
            r[seat] = balanceAction(v, targets::original).action;
        g.advance(r);
    }
    auto base = utility(g, seat);
    for (auto &record : batch) {
        out.write((const char *)record.x.data(), sizeof(record.x));
        for (int i = 0; i < 8; i++) {
            record.result[i] -= base[i];
            for (int j = 0; j < 2; j++)
                record.control[j][i] -= total[j][i];
        }
        out.write((const char *)record.result.data(), sizeof(record.result));
        for (auto &row : record.control)
            out.write((const char *)row.data(), sizeof(row));
    }
}
int main(int argc, char **argv) {
    if (argc != 4)
        return 2;
    int first = std::stoi(argv[1]), n = std::stoi(argv[2]);
    if (first < 134950000 || n < 1 || first > 136000000 - n)
        return 2;
    std::ofstream out(argv[3], std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    for (int i = 0; i < n; i++)
        collect(first + i, out);
    out.close();
}
