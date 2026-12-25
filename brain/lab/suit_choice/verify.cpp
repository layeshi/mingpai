#include "../../src/b15_suit_choice.hpp"
#include <fstream>
using namespace mingju::regional;
int main(int argc, char **argv) {
    if (argc != 3)
        return 2;
    std::ifstream in(argv[1], std::ios::binary);
    std::ofstream out(argv[2], std::ios::binary);
    suit_choice::Input x{};
    array<float, 96> rest{};
    while (in.read(reinterpret_cast<char *>(&x), sizeof(x))) {
        if (!in.read(reinterpret_cast<char *>(&rest), sizeof(rest)))
            return 2;
        auto y = suit_choice::estimate(x);
        out.write(reinterpret_cast<const char *>(&y), sizeof(y));
    }
    return !in.eof() || !out.good();
}
