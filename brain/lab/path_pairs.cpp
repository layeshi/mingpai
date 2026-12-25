#include "../src/b15_paths.hpp"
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
Outcome follow(regional::Table g, Replies r, int seat, const string &action, const Balance &branch,
               Pair &adj) {
    int left = 2;
    r[seat] = action;
    g.advance(r);
    while (!g.done()) {
        observe(g, seat, adj);
        auto reply = opponents(g, seat);
        auto v = g.view(seat);
        if (!v.packs.empty() || v.left[0] < 16)
            left = 0;
        bool use = left > 0 && paths::eligible(v);
        reply[seat] = balanceAction(v, use ? branch : commit::parent).action;
        if (v.actor == seat && reply[seat].find("PLAY ") == 0 && left > 0)
            --left;
        g.advance(reply);
    }
    return utility(g, seat);
}
void collect(int seed, std::ofstream &out) {
    std::mt19937 rng(seed + 51739);
    int seat = seed % 4;
    regional::Table g(false, shuffleWall(108, seed));
    bool used[2]{};
    vector<Record> batch;
    Pair total{};
    while (!g.done()) {
        observe(g, seat, total);
        auto v = g.view(seat);
        auto r = opponents(g, seat);
        if (batch.size() < 2 && paths::eligible(v)) {
            auto choice = paths::options(v);
            r[seat] = choice.parent;
            if (seed < 146000000 && r[seat] != balanceAction(v, commit::parent).action)
                throw std::logic_error("parent changed");
            for (int i = 0; i < 2; i++) {
                auto &alt = choice.options[i];
                auto &policy = i ? paths::speed : paths::preserve;
                if (seed < 146000000 &&
                    (alt.valid ? alt.move : choice.parent) != balanceAction(v, policy).action)
                    throw std::logic_error("specialist changed");
                if (!alt.valid || used[i] || rng() % 100 >= 82)
                    continue;
                auto control = total;
                auto y = follow(g, r, seat, alt.move, policy, control);
                batch.push_back({alt.x, y, control});
                used[i] = true;
            }
        } else
            r[seat] = balanceAction(v, commit::parent).action;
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
    if (first < 145950000 || n < 1 || first > 147000000 - n)
        return 2;
    std::ofstream out(argv[3], std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    for (int i = 0; i < n; i++)
        collect(first + i, out);
    out.close();
}
