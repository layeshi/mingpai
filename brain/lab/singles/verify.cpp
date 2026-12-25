#include "../../src/b15_singles.hpp"
#include <fstream>
using namespace mingju::regional;
int main(int argc, char **argv) {
    if (argc != 3)
        return 2;
    std::ifstream in(argv[1], std::ios::binary);
    std::ofstream out(argv[2], std::ios::binary);
    singles::Input x;
    array<float, 48> other;
    while (in.read((char *)&x, sizeof(x))) {
        if (!in.read((char *)&other, sizeof(other)))
            return 3;
        auto z = singles::inferSet(x);
        out.write((char *)&z, sizeof(z));
    }
    return !in.eof() || !out.good();
}
