// Both choices start on the same table. Opponents and all later choices
// follow the same fixed policies, even when the two games diverge.
#include "features.hpp"
#include "../cs_outcome.hpp"
#include "practice.hpp"
#include <fstream>
#include <iostream>
#include <random>

using namespace mingju;
using namespace mingju::regional;
namespace {
using Game = mingju::regional::Table;
struct Pair {
    gold::Input x[2];
    array<float, 16> meta;
    sampled::Outcome y[2];
};
static_assert(sizeof(Pair) == 544 * sizeof(float));

Replies decisions(const Game &g, int seat, int other) {
    Replies r;
    for (int s = 0; s < 4; ++s) {
        auto v = g.view(s);
        auto start = Clock::now();
        r[s] = actor::historical(v, s == seat ? 5 : s == (seat + 1) % 4 ? other : 0);
        if (Clock::now() - start >= std::chrono::milliseconds(500))
            throw std::runtime_error("decision timeout");
    }
    return r;
}

size_t alternate(const vector<gold::Input> &rows, size_t chosen, std::mt19937 &rng) {
    vector<double> w(rows.size(), 0);
    bool uniform = rng() % 5 == 0;
    for (size_t i = 0; i < w.size(); ++i) {
        if (i == chosen) continue;
        const auto &x = rows[i];
        auto z = x.data() + 224;
        float q = z[0] + 6*z[1] + 5*z[2] + 19*z[3] - 3*z[4] - 7*z[5] - 2*z[6] - 6*z[7];
        w[i] = uniform ? 1 : std::exp(std::clamp(0.45f*x[232] + 1.2f*q, -12.f, 12.f));
    }
    return std::discrete_distribution<size_t>(w.begin(), w.end())(rng);
}

sampled::Outcome result(const Game &g, int seat) {
    Seats ledger{};
    for (auto &p : g.transfers()) {
        ledger[p.from] -= p.amount;
        ledger[p.to] += p.amount;
    }
    if (!g.done() || ledger != g.scores()) throw std::logic_error("settlement");
    return sampled::utility(g, seat);
}

void record(int seed, std::ofstream &out) {
    Game g(false, shuffleWall(108, seed), Changsha::Gold);
    int seat = seed % 4;
    std::mt19937 rng(seed + 138517);
    int other = rng() % 5 == 0 ? 2 : 0;
    vector<Pair> pairs;
    for (int step = 0; !g.done(); ++step) {
        if (step >= 350) throw std::logic_error("incomplete game");
        auto r = decisions(g, seat, other);
        auto v = g.view(seat);
        if (gold::eligible(v)) {
            bool rare = v.phase == "SEA" || v.fan.total > 0 ||
                std::any_of(v.legal.begin(), v.legal.end(), [](const string &a) {
                    return a.find("OPEN ") == 0;
                });
            unsigned rate = rare ? 100 : v.phase == "PLAY" ? 48 : 19;
            if (rng() % 100 < rate) {
                auto rows = gold::features(v);
                size_t i = std::find(v.legal.begin(), v.legal.end(), r[seat]) - v.legal.begin();
                size_t j = alternate(rows, i, rng);
                if (i == j || i >= rows.size()) throw std::logic_error("invalid pair");
                Pair pair{};
                pair.x[0] = rows.at(i);
                pair.x[1] = rows.at(j);
                auto b = r;
                b[seat] = v.legal[j];
                auto branch = g;
                branch.advance(b);
                for (int t = step + 1; !branch.done(); ++t) {
                    if (t >= 350) throw std::logic_error("incomplete branch");
                    branch.advance(decisions(branch, seat, other));
                }
                pair.y[1] = result(branch, seat);
                pair.meta = {float(seed - 161000000), float(seat), float(step), float(i), float(j),
                             float(rows.size()), float(actor::kind(r[seat])), float(actor::kind(b[seat])),
                             float(v.left[0]), float(other), 0, float(branch.scores()[seat]), 2};
                pairs.push_back(pair);
            }
        }
        g.advance(r);
    }
    auto y = result(g, seat);
    for (auto &p : pairs) {
        p.y[0] = y;
        p.meta[10] = g.scores()[seat];
        out.write(reinterpret_cast<const char *>(&p), sizeof(p));
    }
}
} // namespace

int main(int argc, char **argv) {
    if (argc != 4) return 2;
    int first = std::stoi(argv[1]), n = std::stoi(argv[2]);
    if (first < 160990000 || n < 1 || first > 161100000 - n) return 2;
    std::ofstream out(argv[3], std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    for (int i = first; i < first + n; ++i) {
        try { record(i, out); }
        catch (const std::exception &e) {
            std::cerr << i << " " << e.what() << "\n";
            return 1;
        }
    }
    out.close();
}
