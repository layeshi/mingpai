#include "../src/b15_cs_contrast.hpp"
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
        reply[seat] = balanceAction(g.view(seat), contrast::parent).action;
        g.advance(reply);
    }
    return utility(g, seat);
}
void collect(int seed, std::ofstream &out) {
    std::mt19937 rng(seed + 63527);
    int seat = seed % 4;
    regional::Table g(false, shuffleWall(108, seed));
    vector<Record> batch;
    Pair total{};
    while (!g.done()) {
        observe(g, seat, total);
        auto v = g.view(seat);
        auto r = opponents(g, seat);
        r[seat] = balanceAction(v, contrast::parent).action;
        if (batch.size() < 2 && contrast::eligible(v) &&
            rng() % 100 < (v.phase == "DISCARD" ? 48 : 26)) {
            contrast::Set choices(v, r[seat]);
            if (!choices.ids.empty()) {
                const auto &b = choices.list[choices.ids[rng() % choices.ids.size()]];
                const auto &a = choices.list[choices.original];
                contrast::Context ctx(v);
                auto left = ctx.profile(v, a), right = ctx.profile(v, b);
                auto x = ctx.encode(v, left, right);
                if (seed < 147000000) {
                    auto y = ctx.encode(v, right, left);
                    for (int k = 0; k < 256; k++)
                        if (y[k] != (k < 112 ? -x[k] : x[k]))
                            throw std::logic_error("order");
                }
                auto control = total;
                auto y = follow(g, r, seat, b.action, control);
                batch.push_back({x, y, control});
            }
        }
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
    if (first < 146950000 || n < 1 || first > 148000000 - n)
        return 2;
    std::ofstream out(argv[3], std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    for (int i = 0; i < n; i++)
        collect(first + i, out);
    out.close();
}
