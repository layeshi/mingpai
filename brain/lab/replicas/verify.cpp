#include "../../src/b15_replicas.hpp"
#include <fstream>
using namespace mingju::regional;
int main(int argc, char **argv) {
    if (argc != 3)
        return 2;
    std::ifstream in(argv[1], std::ios::binary);
    std::ofstream out(argv[2], std::ios::binary);
    replicas::Raw a{}, b{};
    while (in.read((char *)a.data(), sizeof(a))) {
        if (!in.read((char *)b.data(), sizeof(b)))
            return 2;
        auto r = replicas::scores(a, b);
        out.write((const char *)r.data(), sizeof(r));
    }
    if (!in.eof() || !out.good())
        return 2;
}
