#include "structure.hpp"
#include <fstream>
#include <iostream>
using namespace mingju::regional::belief;
int main(int argc, char **argv) {
    if (argc != 4)
        return 2;
    int first = std::stoi(argv[1]);
    if (first < 151000000 || first >= 151064000 || first % 500)
        return 2;
    std::ifstream in(argv[2], std::ios::binary);
    if (!in)
        return 2;
    std::ofstream out(argv[3], std::ios::binary);
    std::mt19937 rng(first + 981);
    int n = 0;
    while (in.peek() != EOF) {
        Board x{};
        std::array<Cards, 3> truth{};
        for (int i = 0; i < 3; i++)
            for (int t = 0; t < 27; t++) {
                std::array<float, 8> label{};
                if (!in.read((char *)x[i][t].data(), sizeof(Input)) ||
                    !in.read((char *)label.data(), sizeof(label)))
                    return 3;
                if (label[0] != int(label[0]) || int(label[0]) + 151000000 < first ||
                    int(label[0]) + 151000000 >= first + 500)
                    return 4;
                truth[i][t] = int(label[6]);
            }
        auto info = reconstruct(x);
        Model model(info, [&](int i, int t) { return x[i][t]; });
        std::array<Deal, 16> decoys;
        for (auto &d : decoys)
            d = model.sample(rng);
        for (int i = 0; i < 3; i++) {
            Context ctx(x[i]);
            auto write = [&](const Cards &h) {
                auto f = ctx.encode(h);
                out.write((const char *)f.data(), sizeof(f));
            };
            write(truth[i]);
            for (auto &d : decoys)
                write(d[i]);
        }
        n++;
    }
    out.close();
    return n && out.good() ? 0 : 5;
}
