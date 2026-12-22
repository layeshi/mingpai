#include "network.hpp"
#include "practice.hpp"
#include <iomanip>
#include <iostream>
using namespace mingju::mcr;
int main(int argc, char **argv) {
    if (argc != 2) return 1;
    Network net(argv[1]);
    for (int seed = 183; seed < 199; seed++) {
        Table table(mingju::shuffleWall(136, seed), 0);
        Replies pass{"PASS", "PASS", "PASS", "PASS"};
        table.advance(pass);
        table.advance(pass);
        auto v = table.view(0);
        auto x = features(v);
        for (float f : x)
            std::cout << int(f);
        std::cout << " ";
        for (auto &a : v.legal)
            std::cout << actionId(v, a) << ",";
        for (float f : net.logits(x))
            std::cout << " " << std::setprecision(9) << f;
        std::cout << "\n";
    }
}
