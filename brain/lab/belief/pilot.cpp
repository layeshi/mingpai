#include "../../src/b15_simulated.hpp"
#include "practice.hpp"
#include <iostream>
#include <chrono>
using namespace mingju;
using namespace mingju::regional;
int main(int argc, char **) {
    bool wide = argc > 1;
    int proposals = argc > 2 ? 64 : 0;
    int first = proposals ? 152950000 : wide ? 151951000 : 151950000;
    int probes = 0, changes = 0, choices = 0;
    long long peak = 0, spent = 0;
    for (int seed = first; seed < first + 128; seed++) {
        int seat = seed % 4;
        regional::Table g(false, shuffleWall(108, seed));
        while (!g.done()) {
            auto v = g.view(seat);
            auto start = std::chrono::steady_clock::now();
            simulation::Trial q(v, 16, wide, proposals);
            long long us = std::chrono::duration_cast<std::chrono::microseconds>(
                               std::chrono::steady_clock::now() - start)
                               .count();
            peak = std::max(peak, us);
            if (us >= 500000 || q.first != actor::play(v, 785))
                throw std::logic_error("pilot");
            choices += v.legal.size() > 1;
            if (q.samples) {
                probes++;
                spent += us;
                belief::Public info(v);
                belief::Model posterior(v, info);
                std::mt19937 gen(seed + 17267);
                auto sample = posterior.sample(gen);
                vector<int> wall;
                for (int t = 0; t < 27; t++)
                    for (int i = 0; i < sample[3][t]; i++)
                        wall.push_back(t);
                std::shuffle(wall.begin(), wall.end(), gen);
                auto fake = regional::Table::simulatedChangsha(v, sample, wall);
                auto replacement = fake.view(seat);
                simulation::Trial other(replacement, 16, wide, proposals);
                if (q.first != other.first || q.second != other.second || q.margin != other.margin ||
                    q.samples != other.samples)
                    throw std::logic_error("hidden state affected decision");
                if (q.sum != other.sum || q.samples != 16)
                    throw std::logic_error("unstable");
            }
            auto r = sampled::opponents(g, seat);
            Balance w{6, 1, 100, 300, 400, 40, 0, 80, 30, 60};
            w[23] = proposals ? 793 : wide ? 792 : 791;
            r[seat] = q.pick(w);
            changes += r[seat] != q.first;
            g.advance(r);
        }
    }
    std::cout << choices << " " << probes << " " << changes << " " << peak << " " << spent << "\n";
    return probes ? 0 : 2;
}
