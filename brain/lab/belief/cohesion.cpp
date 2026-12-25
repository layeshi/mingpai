#include "../../src/b15_belief.hpp"
#include "../../src/b15_waits.hpp"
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
    std::mt19937 rng(762183);
    Tally totals[3]{};
    for (int i = 0; i < 64; i++) {
        auto draw = model.sample(rng);
        for (int s = 0; s < 3; s++) {
            auto y = summarize(draw[s], packs[s], legal);
            for (int j = 0; j < 10; j++)
                totals[s][j] += y[j] / 64;
        }
    }
    for (int s = 0; s < 3; s++) {
        auto truth = summarize(label[s], packs[s], legal);
        std::cout << p.remaining << " " << packs[s].size() << " " << __builtin_popcount(legal);
        for (auto a : {truth, totals[s]})
            for (double y : a)
                std::cout << " " << y;
        std::cout << "\n";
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
