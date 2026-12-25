// Emit logits from a generated training probe to compare with the training implementation.
#include "../../src/b15_transition.hpp"
#include <fstream>
using namespace mingju::regional;
int main(int argc, char **argv) {
    if (argc != 4)
        return 2;
    std::ifstream in(argv[1], std::ios::binary);
    std::ofstream out(argv[2], std::ios::binary);
    actor::Features x{};
    array<float, 16> metadata{};
    while (in.read((char *)x.data(), sizeof(x))) {
        if (!in.read((char *)metadata.data(), sizeof(metadata)))
            return 2;
        int version = std::stoi(argv[3]);
        auto y = version >= 794 && version <= 810 ? transition::estimate(x, version) : actor::forward(x, version);
        out.write((char *)y.data(), sizeof(y));
    }
    return !out.good() || !in.eof();
}
