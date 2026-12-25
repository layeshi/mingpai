#include "../../src/b15_high_claim.hpp"
#include <fstream>
using namespace mingju::regional;
int main(int argc, char **argv) {
    if (argc != 3)
        return 2;
    std::ifstream in(argv[1], std::ios::binary);
    std::ofstream out(argv[2], std::ios::binary);
    array<float, 3> row;
    while (in.read((char *)row.data(), sizeof(row))) {
        int k = claim_reward::group(int(row[0]), int(row[1]), row[2]);
        array<double, 2> y{double(k), claim_reward::value(k)};
        out.write((const char *)y.data(), sizeof(y));
    }
    if (!in.eof() || !out.good())
        return 2;
}
