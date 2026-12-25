#include "player.hpp"
#include "pool.hpp"
#include "practice.hpp"
#include "../cs_outcome.hpp"
#include <chrono>
#include <fstream>
#include <random>
using namespace mingju;
using namespace mingju::regional;
namespace {
using actor::Player;
using actor::Record;
void game(const Player &player, int seed, std::ofstream &out) {
    int seat = seed % 4;
    std::mt19937 gen(seed + 25711);
    int k = gen() % 10, group = k < 4 ? 0 : k < 7 ? 1 : 2;
    int other = group == 2 ? 1 + gen() % 5 : 0;
    Seats policy{};
    if (group == 1)
        policy.fill(6);
    if (group == 2) {
        int rival = 1 + gen() % 3;
        policy[(seat + rival) % 4] = other;
        policy[(seat + 1 + rival % 3) % 4] = 6;
    }
    policy[seat] = 6;
    vector<Record> data;
    regional::Table g(false, shuffleWall(108, seed));
    while (!g.done()) {
        Replies r;
        for (int s = 0; s < 4; s++) {
            auto start = std::chrono::steady_clock::now();
            auto v = g.view(s);
            r[s] = policy[s] == 6
                       ? player.decide(v, gen, s == seat ? &data : nullptr, group, other, seed)
                       : actor::historical(v, policy[s]);
            if (std::chrono::steady_clock::now() - start >= std::chrono::milliseconds(500))
                throw std::runtime_error("decision timeout");
        }
        g.advance(r);
    }
    auto y = sampled::utility(g, seat);
    array<float, 8> label{float(g.scores()[seat]), y[0], y[1], y[2], y[3], y[4], y[5], y[6]};
    if (std::accumulate(g.scores().begin(), g.scores().end(), 0))
        throw std::logic_error("unbalanced score");
    for (auto &row : data) {
        out.write((const char *)row.x.data(), sizeof(row.x));
        out.write((const char *)row.meta.data(), sizeof(row.meta));
        out.write((const char *)label.data(), sizeof(label));
    }
}
} // namespace
int main(int argc, char **argv) {
    if (argc != 5)
        return 2;
    Player player(argv[1]);
    int first = std::stoi(argv[2]), n = std::stoi(argv[3]);
    if (first < 148950000 || n < 1 || first > 160000000 - n)
        return 2;
    std::ofstream out(argv[4], std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    for (int i = 0; i < n; i++)
        game(player, first + i, out);
    out.close();
}
