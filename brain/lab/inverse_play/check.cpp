#include "consistency.hpp"
#include <fstream>
#include <iostream>
#include <iomanip>
using namespace mingju::regional;
using namespace mingju::regional::belief;
int main(int argc, char **argv) {
    if (argc != 3)
        return 2;
    int first = std::stoi(argv[1]);
    if (first < 151000000 || first >= 151064000 || first % 500)
        return 2;
    std::ifstream in(argv[2], std::ios::binary);
    if (!in)
        return 2;
    std::mt19937 rng(first + 981);
    std::cout << std::setprecision(10);
    while (in.peek() != EOF) {
        Board x{};
        array<Cards, 3> truth{};
        int seed = -1;
        for (int s = 0; s < 3; s++)
            for (int t = 0; t < 27; t++) {
                array<float, 8> label{};
                if (!in.read((char *)x[s][t].data(), sizeof(Input)) ||
                    !in.read((char *)label.data(), sizeof(label)))
                    return 3;
                if (!s && !t)
                    seed = 151000000 + int(label[0]);
                if (seed < first || seed >= first + 500 || int(label[0]) + 151000000 != seed ||
                    label[1] != seed % 4 || label[2] != s || label[3] != t)
                    return 4;
                truth[s][t] = int(label[6]);
            }
        auto info = reconstruct(x);
        Model model(info, [&](int s, int t) { return x[s][t]; });
        array<Deal, 16> decoys;
        for (auto &q : decoys)
            q = model.sample(rng);
        // Recreate the recorded opponent assignment solely for stratified audit output.
        std::mt19937 tag(seed + 15631);
        (void)tag();
        array<int, 3> assigned{};
        if (tag() % 10 < 3)
            assigned[tag() % 3] = 1 + tag() % 5;
        for (int s = 0; s < 3; s++) {
            Context ctx(x[s]);
            inverse_play::Last last(x[s]);
            std::cout << seed << " " << s << " " << int(assigned[s] != 0) << " " << last.tile << " "
                      << info.remaining;
            auto write = [&](const Cards &h) {
                auto y = ctx.encode(h);
                std::cout << " " << std::inner_product(y.begin(), y.end(), csStructure, 0.f) << " "
                          << int(last.agrees(h));
            };
            write(truth[s]);
            for (auto &q : decoys)
                write(q[s]);
            std::cout << "\n";
        }
    }
}
