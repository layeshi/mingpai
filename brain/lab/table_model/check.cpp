#include "../../src/b15_table.hpp"
#include <fstream>
using namespace mingju::regional;
int main(int argc, char **argv) {
    if (argc != 3)
        return 2;
    std::ifstream in(argv[1], std::ios::binary);
    std::ofstream out(argv[2], std::ios::binary);
    array<float, 8> meta;
    tablemodel::Observation x;
    tablemodel::Estimates labels;
    while (in.read((char *)meta.data(), sizeof(meta))) {
        if (!in.read((char *)&x, sizeof(x)) || !in.read((char *)&labels, sizeof(labels)))
            return 3;
        auto y = tablemodel::inferTable(x);
        out.write((char *)&y, sizeof(y));
    }
    return !in.eof() || !out.good();
}
