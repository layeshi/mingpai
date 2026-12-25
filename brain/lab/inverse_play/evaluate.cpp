#include "profile.hpp"
#include "../actor/pool.hpp"
#include "practice.hpp"
#include <chrono>
#include <fstream>
#include <iostream>
using namespace mingju;
using namespace mingju::regional;
using namespace mingju::regional::belief;
namespace {
using Clock = std::chrono::steady_clock;
using StyleWeights = array<double, 145>;
using Metrics = array<double, 6>;
struct Hand {
    Cards h;
    unsigned win = 0, big = 0;
    Hand(const Cards &cards, const vector<Pack> &p, unsigned legal) : h(cards) {
        Counts c{};
        std::copy(h.begin(), h.end(), c.begin());
        auto mask = waits::State(c, p).masks();
        win = mask.win & legal;
        big = mask.high & legal;
    }
};
struct Estimate {
    array<double, 27> h{}, win{}, big{};
    double sum = 0, sq = 0;
    void add(const Hand &x, double weight) {
        for (int t = 0; t < 27; t++) {
            h[t] += weight * x.h[t];
            win[t] += weight * ((x.win >> t) & 1u);
            big[t] += weight * ((x.big >> t) & 1u);
        }
        sum += weight;
        sq += weight * weight;
    }
    Metrics evaluate(const Hand &x, unsigned legal) const {
        Metrics d{};
        int k = __builtin_popcount(legal);
        if (!k || sum <= 0)
            throw std::logic_error("zero mass");
        for (int t = 0; t < 27; t++) {
            d[0] += std::pow(h[t] / sum - x.h[t], 2) / 27;
            if (!(legal & (1u << t)))
                continue;
            d[1] += std::pow(win[t] / sum - ((x.win >> t) & 1u), 2) / k;
            d[2] += std::pow(big[t] / sum - ((x.big >> t) & 1u), 2) / k;
            d[3] += win[t] / sum / k;
            d[4] += big[t] / sum / k;
        }
        d[5] = sum * sum / sq;
        return d;
    }
};
struct Prediction {
    array<array<Estimate, 4>, 3> results{};
    array<double, 3> style{};
    unsigned legal = 0;
    Prediction(const View &v, const Public &info, const StyleWeights &w) {
        Board b{};
        for (int s = 0; s < 3; s++) {
            for (int t = 0; t < 27; t++)
                b[s][t] = info.encode(v, s, t);
            auto f = inverse_play::profile(b[s]);
            double val = std::inner_product(f.begin(), f.end(), w.begin(), w.back());
            style[s] = 1. / (1 + std::exp(-val));
        }
        for (int t = 0; t < 27; t++)
            if (v.hand[t])
                legal |= 1u << t;
        Model model(info, [&](int s, int t) { return b[s][t]; });
        Shaped shape(b);
        array<inverse_play::Last, 3> last{inverse_play::Last(b[0]), inverse_play::Last(b[1]),
                                          inverse_play::Last(b[2])};
        unsigned seed = 50833u + v.seat;
        for (int t = 0; t < 27; t++)
            seed = seed * 31u + v.hand[t] + 7 * v.visible[t];
        for (int k = 0; k < v.river.size; k++)
            seed = seed * 31u + v.river.tile[k];
        std::mt19937 gen(seed);
        for (int i = 0; i < 32; i++) {
            auto draw = shape.sample(model, gen, 64, 1.f);
            for (int s = 0; s < 3; s++) {
                Hand hand(draw[s], last[s].packs, legal);
                bool match = last[s].tile >= 0 && last[s].agrees(draw[s]);
                double p = style[s];
                array<double, 4> mass = {1., match ? 9. : 1., match && p > .8 ? 9. : 1.,
                                         match ? std::pow(3., std::max(0., 2 * p - 1)) : 1.};
                for (int j = 0; j < 4; j++)
                    results[s][j].add(hand, mass[j]);
            }
        }
    }
};
using Row = array<double, 36>;
void guard(Clock::time_point start) {
    if (Clock::now() - start >= std::chrono::milliseconds(500))
        throw std::runtime_error("decision timeout");
}
int sample(int seed, const StyleWeights &w, std::ofstream &out, double &peak) {
    std::mt19937 rng(seed + 15631);
    int seat = seed % 4, threshold = 1 + rng() % 54;
    Seats policy{};
    if (rng() % 10 < 3)
        policy[(seat + 1 + rng() % 3) % 4] = 1 + rng() % 5;
    regional::Table table(false, shuffleWall(108, seed));
    while (!table.done()) {
        auto start = Clock::now();
        auto v = table.view(seat);
        if (v.actor == seat && (v.phase == "DRAW" || v.phase == "DISCARD") &&
            v.left[0] <= threshold && v.legal.size() > 1 && v.fan.total <= 0) {
            Public obs(v);
            if (obs.status)
                return obs.status;
            Prediction pred(v, obs, w);
            guard(start);
            peak = std::max(peak, std::chrono::duration<double>(Clock::now() - start).count());
            for (int s = 0; s < 3; s++) {
                int who = (seat + s + 1) % 4;
                auto u = table.view(who);
                Cards cards{};
                std::copy_n(u.hand.begin(), 27, cards.begin());
                Hand actual(cards, u.packs, pred.legal);
                if (std::accumulate(cards.begin(), cards.end(), 0) != obs.slots[s])
                    throw std::logic_error("invalid hand");
                for (int t = 0; t < 27; t++)
                    if (v.hand[t]) {
                        auto h = u.hand;
                        ++h[t];
                        int q = points(h, u.packs, -1);
                        if (bool(actual.win & (1u << t)) != (q > 0) ||
                            bool(actual.big & (1u << t)) != (q == 6))
                            throw std::logic_error("wait mismatch");
                    }
                auto k = __builtin_popcount(pred.legal);
                Row row{double(seed),
                        double(seat),
                        double(s),
                        double(policy[who]),
                        double(v.left[0]),
                        double(k),
                        double(__builtin_popcount(actual.win)) / k,
                        double(__builtin_popcount(actual.big)) / k,
                        pred.style[s],
                        double(v.lastTurn[who] > 0),
                        double(v.phase == "DISCARD"),
                        double(u.packs.size())};
                int j = 12;
                for (auto &m : pred.results[s])
                    for (double value : m.evaluate(actual, pred.legal))
                        row.at(j++) = value;
                out.write((const char *)row.data(), sizeof(row));
            }
            return 0;
        }
        Replies replies;
        for (int s = 0; s < 4; s++)
            replies[s] = actor::historical(table.view(s), s == seat ? 5 : policy[s]);
        guard(start);
        table.advance(replies);
    }
    return 1;
}
} // namespace
int main(int argc, char **argv) {
    if (argc != 5)
        return 2;
    int first = std::stoi(argv[1]), count = std::stoi(argv[2]);
    if (first < 155240000 || count <= 0 || first > 155250000 - count)
        return 2;
    StyleWeights w{};
    std::ifstream input(argv[3], std::ios::binary);
    if (!input.read((char *)w.data(), sizeof(w)) || input.peek() != EOF)
        return 2;
    std::ofstream out(argv[4], std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    double peak = 0;
    array<int, 4> tally{};
    for (int i = 0; i < count; i++)
        tally.at(sample(first + i, w, out, peak))++;
    out.close();
    for (int n : tally)
        std::cout << n << " ";
    std::cout << peak << "\n";
}
