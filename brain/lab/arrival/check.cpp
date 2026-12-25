#include "../../src/b15_arrival.hpp"
#include <fstream>
using namespace mingju::regional;
int main(int argc, char **argv) {
    if (argc != 3)
        return 2;
    std::ifstream in(argv[1], std::ios::binary);
    std::ofstream out(argv[2], std::ios::binary);
    array<float, 8> meta;
    arrival::Input x{};
    while (in.read((char *)x.data(), sizeof(x))) {
        if (!in.read((char *)meta.data(), sizeof(meta)))
            return 3;
        auto y = arrival::predict(x);
        out.write((char *)y.data(), sizeof(y));
    }
    return !in.eof() || !out.good();
}
