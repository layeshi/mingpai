#include "public.hpp"
#include "../actor/pool.hpp"
#include "practice.hpp"
#include <fstream>
#include <random>
using namespace mingju;
using namespace mingju::regional;
int sample(int seed, std::ofstream &out) {
    std::mt19937 rng(seed + 15631);
    int seat = seed % 4, threshold = 1 + rng() % 54;
    Seats policy{};
    if (rng() % 10 < 3)
        policy[(seat + 1 + rng() % 3) % 4] = 1 + rng() % 5;
    Balance own{};
    own[23] = 785;
    regional::Table table(false, shuffleWall(108, seed));
    while (!table.done()) {
        auto v = table.view(seat);
        if (v.actor == seat && (v.phase == "DRAW" || v.phase == "DISCARD") && v.left[0] <= threshold &&
            v.legal.size() > 1 && v.fan.total <= 0) {
            belief::Public obs(v);
            if (obs.status)
                return obs.status;
            // Opponent hands and the remaining stock are used exclusively for the training labels.
            array<Counts, 3> hidden{};
            auto stock = obs.unseen;
            for (int i = 0; i < 3; i++) {
                int s = (seat + i + 1) % 4;
                auto u = table.view(s);
                hidden[i] = u.hand;
                if (std::accumulate(hidden[i].begin(), hidden[i].end(), 0) != obs.slots[i] ||
                    std::accumulate(table.revealed(s).begin(), table.revealed(s).end(), 0))
                    throw std::logic_error("hand size mismatch");
                for (int t = 0; t < 27; t++)
                    if ((stock[t] -= hidden[i][t]) < 0)
                        throw std::logic_error("negative stock");
            }
            if (std::accumulate(stock.begin(), stock.end(), 0) != obs.remaining)
                throw std::logic_error("stock count");
            for (int i = 0; i < 3; i++)
                for (int t = 0; t < 27; t++) {
                    auto row = obs.encode(v, i, t);
                    array<float, 8> labels{float(seed - 151000000),
                                           float(seat),
                                           float(i),
                                           float(t),
                                           float(obs.slots[i]),
                                           float(obs.remaining),
                                           float(hidden[i][t]),
                                           float(stock[t])};
                    out.write((const char *)row.data(), sizeof(row));
                    out.write((const char *)labels.data(), sizeof(labels));
                }
            return 0;
        }
        Replies r;
        for (int s = 0; s < 4; s++)
            r[s] =
                s == seat ? balanceAction(v, own).action : actor::historical(table.view(s), policy[s]);
        table.advance(r);
    }
    return 1;
}
int main(int argc, char **argv) {
    if (argc != 4)
        return 2;
    int first = std::stoi(argv[1]), count = std::stoi(argv[2]);
    if (first < 150950000 || count < 1 || first > 153000000 - count)
        return 2;
    std::ofstream out(argv[3], std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    array<int, 4> cases{};
    for (int i = 0; i < count; i++)
        cases.at(sample(first + i, out))++;
    out.close();
    std::ofstream summary(string(argv[3]) + ".counts");
    for (int n : cases)
        summary << n << " ";
    summary << "\n";
    return !summary.good();
}
