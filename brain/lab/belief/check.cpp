#include "../../src/b15_belief.hpp"
#include <chrono>
#include <fstream>
#include <iostream>
using namespace mingju::regional;
int main(int argc, char **argv) {
    if (argc != 3)
        return 2;
    std::ifstream in(argv[1], std::ios::binary);
    std::ofstream out(argv[2], std::ios::binary);
    std::mt19937 rng(39581);
    int boards = 0;
    double seconds = 0;
    while (in.peek() != EOF) {
        belief::Input input[3][27]{};
        array<float, 8> ignore{};
        for (auto &row : input)
            for (auto &x : row) {
                if (!in.read((char *)x.data(), sizeof(x)) ||
                    !in.read((char *)ignore.data(), sizeof(ignore)))
                    return 2;
            }
        // Reconstruct all capacities from public inputs, including the wall.
        mingju::mcr::View dummy{};
        belief::Public p(dummy);
        p.status = 0;
        p.remaining = 0;
        for (int t = 0; t < 27; t++) {
            p.unseen[t] = std::lround(4 * input[0][t][261]);
            p.remaining += p.unseen[t];
        }
        for (int s = 0; s < 3; s++) {
            p.slots[s] = std::lround(13 * input[s][0][258]);
            p.remaining -= p.slots[s];
        }
        belief::Model model(p, [&](int s, int t) { return input[s][t]; });
        belief::Matrix avg{};
        auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < 256; i++) {
            auto a = model.sample(rng);
            for (int s = 0; s < 4; s++)
                if (std::accumulate(a[s].begin(), a[s].end(), 0) != model.slots[s])
                    return 3;
            for (int t = 0; t < 27; t++) {
                int sum = 0;
                for (int s = 0; s < 4; s++) {
                    if (a[s][t] < 0 || a[s][t] > 4)
                        return 4;
                    avg[s][t] += a[s][t] / 256.;
                    sum += a[s][t];
                }
                if (sum != p.unseen[t])
                    return 5;
            }
        }
        seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        out.write((const char *)model.expected.data(), sizeof(model.expected));
        out.write((const char *)avg.data(), sizeof(avg));
        boards++;
    }
    if (!boards || !out.good())
        return 6;
    std::cout << boards << " " << seconds << "\n";
}
