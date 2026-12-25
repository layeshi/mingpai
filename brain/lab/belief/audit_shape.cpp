#include "../../src/b15_shape_draw.hpp"
#include <chrono>
#include <fstream>
#include <iostream>
using namespace mingju::regional;
namespace {
using Tally = array<double, 10>;
using Board = array<array<belief::Input, 27>, 3>;
Tally summarize(const array<int, 27> &h, const vector<Pack> &packs, unsigned legal) {
    Counts hand{};
    int pairs = 0, triples = 0, links = 0, isolated = 0;
    for (int k = 0; k < 27; k++) {
        hand[k] = h[k];
        pairs += h[k] >= 2;
        triples += h[k] >= 3;
        links += h[k] && k % 9 < 8 && h[k + 1];
        int near = 0;
        for (int i : {-2, -1, 1, 2})
            if (k + i >= 0 && (k + i) / 9 == k / 9)
                near += h[k + i];
        isolated += h[k] == 1 && !near;
    }
    auto mask = waits::State(hand, packs).masks();
    for (auto &p : packs)
        if (h[p.tile]) {
            mask.win &= ~(1u << p.tile);
            mask.high &= ~(1u << p.tile);
        }
    return {double(pairs),
            double(triples),
            double(links),
            double(isolated),
            double(mask.win != 0),
            double(mask.high != 0),
            double((mask.win & legal) != 0),
            double((mask.high & legal) != 0),
            double(__builtin_popcount(mask.win & legal)),
            double(__builtin_popcount(mask.high & legal))};
}
void log(const Board &x, const array<array<int, 27>, 3> &label) {
    mingju::mcr::View dummy{};
    belief::Public p(dummy);
    p.status = 0;
    p.remaining = 0;
    unsigned legal = 0;
    vector<Pack> packs[3];
    for (int t = 0; t < 27; t++) {
        p.unseen[t] = std::lround(4 * x[0][t][261]);
        p.remaining += p.unseen[t];
        if (x[0][t][262] > 0)
            legal |= 1u << t;
    }
    for (int s = 0; s < 3; s++) {
        p.slots[s] = std::lround(13 * x[s][0][258]);
        p.remaining -= p.slots[s];
        for (int t = 0; t < 27; t++)
            if (x[s][t][271])
                packs[s].push_back({2, t, 1});
        if (p.slots[s] + 3 * int(packs[s].size()) != 13)
            throw std::logic_error("melds");
    }
    belief::Model model(p, [&](int s, int t) { return x[s][t]; });
    belief::Shaped shape(x);
    for (int n : {0, 16, 64}) {
        std::mt19937 rng(762183 + n);
        Tally totals[3]{};
        belief::Matrix mean{};
        auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < 32; i++) {
            auto draw = n ? shape.sample(model, rng, n, 1.f) : model.sample(rng);
            for (int s = 0; s < 4; s++) {
                if (std::accumulate(draw[s].begin(), draw[s].end(), 0) != model.slots[s])
                    throw std::logic_error("changed capacity");
                for (int t = 0; t < 27; t++) {
                    if (draw[s][t] < 0 || draw[s][t] > 4)
                        throw std::logic_error("invalid sample");
                    mean[s][t] += double(draw[s][t]) / 32;
                }
                if (s == 3)
                    continue;
                auto y = summarize(draw[s], packs[s], legal);
                for (int j = 0; j < 10; j++)
                    totals[s][j] += y[j] / 32;
            }
            for (int t = 0; t < 27; t++)
                if (draw[0][t] + draw[1][t] + draw[2][t] + draw[3][t] != p.unseen[t])
                    throw std::logic_error("changed copies");
        }
        double seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        for (int s = 0; s < 3; s++) {
            auto truth = summarize(label[s], packs[s], legal);
            double sq = 0;
            for (int t = 0; t < 27; t++)
                sq += std::pow(label[s][t] - mean[s][t], 2);
            std::cout << n << " " << p.remaining << " " << packs[s].size() << " "
                      << __builtin_popcount(legal) << " " << sq / 27 << " " << seconds / 32;
            for (auto a : {truth, totals[s]})
                for (double y : a)
                    std::cout << " " << y;
            std::cout << "\n";
        }
    }
}
} // namespace
int main(int argc, char **argv) {
    std::cout.precision(12);
    for (int file = 1; file < argc; file++) {
        std::ifstream in(argv[file], std::ios::binary);
        if (!in)
            return 2;
        while (in.peek() != EOF) {
            Board x{};
            array<array<int, 27>, 3> target{};
            for (int s = 0; s < 3; s++)
                for (int t = 0; t < 27; t++) {
                    array<float, 8> meta{};
                    if (!in.read((char *)x[s][t].data(), sizeof(belief::Input)) ||
                        !in.read((char *)meta.data(), sizeof(meta)))
                        return 3;
                    target[s][t] = int(meta[6]);
                }
            log(x, target);
        }
    }
}
