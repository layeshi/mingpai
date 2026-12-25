#include "../../src/b15_window.hpp"
#include <fstream>
using namespace mingju::regional;
int main(int argc, char **argv) {
    if (argc != 3)
        return 2;
    std::ifstream in(argv[1], std::ios::binary);
    std::ofstream out(argv[2], std::ios::binary);
    array<float,12> meta{};
    tiles::Board board{};
    array<float,216> labels{};
    while (in.read(reinterpret_cast<char *>(&meta), sizeof(meta))) {
        if (!in.read(reinterpret_cast<char *>(&board), sizeof(board)) ||
            !in.read(reinterpret_cast<char *>(&labels), sizeof(labels)))
            return 2;
        auto prediction = pungwindow::predict(board,meta[2],meta[3],meta[4]);
        out.write(reinterpret_cast<const char *>(&prediction),sizeof(prediction));
    }
    return !out.good() || !in.eof();
}
