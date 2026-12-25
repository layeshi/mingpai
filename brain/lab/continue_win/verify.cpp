#include "../../src/b15_later.hpp"
#include <fstream>
using namespace mingju::regional;
int main(int argc, char **argv) {
    if (argc != 3)
        return 2;
    std::ifstream in(argv[1], std::ios::binary);
    std::ofstream out(argv[2], std::ios::binary);
    later::Input row{};
    array<float,80> meta{};
    while (in.read(reinterpret_cast<char *>(&row), sizeof(row))) {
        if (!in.read(reinterpret_cast<char *>(&meta),sizeof(meta)))
            return 2;
        double d = later::improvement(row);
        out.write(reinterpret_cast<const char*>(&d),sizeof(d));
    }
    return !out.good() || !in.eof();
}
