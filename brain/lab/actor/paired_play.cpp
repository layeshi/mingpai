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
using Label = array<float, 8>;
using Clock = std::chrono::steady_clock;
void check_time(Clock::time_point start) {
    if (Clock::now() - start >= std::chrono::milliseconds(500))
        throw std::runtime_error("decision timeout");
}
Label settle(const regional::Table &g, int seat) {
    auto y = sampled::utility(g, seat);
    if (std::accumulate(g.scores().begin(), g.scores().end(), 0))
        throw std::logic_error("unbalanced score");
    return {float(g.scores()[seat]), y[0], y[1], y[2], y[3], y[4], y[5], y[6]};
}
Label alternative(regional::Table g, Replies r, int seat, const string &alt, const Player &player,
                  std::mt19937 gen, const Seats &policy) {
    r[seat] = alt;
    g.advance(r);
    while (!g.done()) {
        for (int s = 0; s < 4; s++) {
            auto start = Clock::now();
            auto v = g.view(s);
            r[s] = policy[s] == 6 ? player.decide(v, gen, nullptr, 0, 0, 0)
                                  : actor::historical(v, policy[s]);
            check_time(start);
        }
        g.advance(r);
    }
    return settle(g, seat);
}
void game(const Player &player, int seed, std::ofstream &out, bool distinct) {
    std::mt19937 second(seed + 172655);
    vector<Label> values;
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
        size_t before = data.size();
        Replies r;
        for (int s = 0; s < 4; s++) {
            auto start = Clock::now();
            auto v = g.view(s);
            r[s] = policy[s] == 6
                       ? player.decide(v, gen, s == seat ? &data : nullptr, group, other, seed)
                       : actor::historical(v, policy[s]);
            check_time(start);
        }
        if (data.size() > before) {
            auto v = g.view(seat);
            vector<double> p;
            for (size_t i = before; i < data.size(); i++)
                p.push_back(data[i].meta[8]);
            int b;
            if (distinct) {
                auto current = std::find(v.legal.begin(), v.legal.end(), r[seat]) - v.legal.begin();
                double total = std::accumulate(p.begin(), p.end(), 0.);
                p.at(current) = 0;
                double mass = std::accumulate(p.begin(), p.end(), 0.) / total;
                b = std::generate_canonical<double, 32>(second) < std::min(1., mass / .20)
                        ? std::discrete_distribution<int>(p.begin(), p.end())(second)
                        : int(current);
            } else {
                b = std::discrete_distribution<int>(p.begin(), p.end())(second);
            }
            Label y{};
            if (v.legal[b] != r[seat])
                y = alternative(g, r, seat, v.legal[b], player, gen, policy);
            for (size_t i = before; i < data.size(); i++) {
                data[i].meta[11] = int(i - before) == b;
                values.push_back(y);
            }
        }
        g.advance(r);
    }
    auto label = settle(g, seat);
    for (size_t i = 0; i < data.size();) {
        size_t n = size_t(data[i].meta[3]);
        bool same = false;
        for (size_t j = i; j < i + n; j++)
            same |= data[j].meta[6] && data[j].meta[11];
        for (size_t j = i; j < i + n; j++) {
            auto &row = data[j];
            out.write((const char *)row.x.data(), sizeof(row.x));
            out.write((const char *)row.meta.data(), sizeof(row.meta));
            out.write((const char *)label.data(), sizeof(label));
            out.write((const char *)(same ? label : values[j]).data(), sizeof(label));
        }
        i += n;
    }
}
} // namespace
int main(int argc, char **argv) {
    const bool distinct = argc == 6 && string(argv[1]) == "--distinct";
    if (distinct) {
        --argc;
        ++argv;
    }
    if (argc != 5)
        return 2;
    Player player(argv[1]);
    int first = std::stoi(argv[2]), n = std::stoi(argv[3]);
    if (first < 149950000 || n < 1 || first > 160000000 - n)
        return 2;
    std::ofstream out(argv[4], std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    for (int i = 0; i < n; i++)
        game(player, first + i, out, distinct);
    out.close();
}
