#include "../../src/b15_switching.hpp"
#include <fstream>
using namespace mingju::regional;
int main(int argc, char **argv) {
    if (argc != 3)
        return 2;
    std::ifstream in(argv[1], std::ios::binary);
    std::ofstream out(argv[2], std::ios::binary);
    switching::Input x{};
    array<float, 112> data{};
    while (in.read(reinterpret_cast<char *>(&x), sizeof(x))) {
        if (!in.read(reinterpret_cast<char *>(&data), sizeof(data)))
            return 2;
        double q = switching::margin(x);
        out.write(reinterpret_cast<const char *>(&q), sizeof(q));
    }
    return !in.eof() || !out.good();
}
