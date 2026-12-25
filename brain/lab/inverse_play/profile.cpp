#include "profile.hpp"
#include <fstream>
using namespace mingju::regional;
using namespace mingju::regional::belief;
int main(int argc, char **argv) {
    if (argc != 4)
        return 2;
    int first = std::stoi(argv[1]);
    if (first < 151000000 || first >= 151064000 || first % 500)
        return 2;
    std::ifstream in(argv[2], std::ios::binary);
    if (!in)
        return 2;
    std::ofstream out(argv[3], std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    while (in.peek() != EOF) {
        Board x{};
        int seed = -1;
        for (int s = 0; s < 3; s++)
            for (int t = 0; t < 27; t++) {
                array<float, 8> label{};
                if (!in.read((char *)x[s][t].data(), sizeof(Input)) ||
                    !in.read((char *)label.data(), sizeof(label)))
                    return 3;
                if (!s && !t)
                    seed = 151000000 + int(label[0]);
                if (seed < first || seed >= first + 500 || int(label[0]) + 151000000 != seed ||
                    label[1] != seed % 4 || label[2] != s || label[3] != t)
                    return 4;
            }
        std::mt19937 tag(seed + 15631);
        (void)tag();
        array<int, 3> assigned{};
        if (tag() % 10 < 3)
            assigned[tag() % 3] = 1 + tag() % 5;
        for (int s = 0; s < 3; s++) {
            auto a = inverse_play::profile(x[s]);
            auto last = inverse_play::Last(x[s]);
            array<float, 4> m{float(seed - 151000000), float(s), float(assigned[s]),
                              float(last.tile)};
            out.write((const char *)a.data(), sizeof(a));
            out.write((const char *)m.data(), sizeof(m));
        }
    }
    out.close();
}
