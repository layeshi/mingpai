// Recover public inputs at the original preassigned decision. No branch result is read.
#include "tokens.hpp"
#include "../actor/returns.hpp"
#include "practice.hpp"
#include <fstream>
using namespace mingju;
using namespace mingju::regional;
namespace {
void record(int seed, std::ofstream &out) {
    std::mt19937 gen(seed + 399117);
    int target = gen() % 12, seat = seed % 4, step = 0;
    regional::Table g(false, shuffleWall(108, seed));
    auto policy = actor::lineup(seed);
    while (!g.done()) {
        auto v = g.view(seat);
        auto r = actor::responses(g, policy);
        if (v.phase != "START" && v.legal.size() > 1 && step++ == target) {
            actor::Observation obs(v);
            auto x = obs.choices();
            auto board = tiles::encode(v, obs.pool);
            out.write(reinterpret_cast<const char *>(&board), sizeof(board));
            for (size_t i = 0; i < x.size(); i++) {
                array<float, 8> meta{float(seed - 154100000), float(seat), float(target),
                                     float(v.left[0]), float(x.size()), float(i),
                                     float(v.legal[i] == r[seat]), float(tiles::tileOf(v, v.legal[i]))};
                out.write(reinterpret_cast<const char *>(&x[i]), sizeof(x[i]));
                out.write(reinterpret_cast<const char *>(&meta), sizeof(meta));
            }
            return;
        }
        g.advance(r);
    }
}
} // namespace
int main(int argc, char **argv) {
    if (argc != 4)
        return 2;
    int first = std::stoi(argv[1]), n = std::stoi(argv[2]);
    if (n <= 0 || !((first == 154100000 && n == 128) ||
                    (first >= 154120000 && first <= 154144576 - n)))
        return 2;
    std::ofstream out(argv[3], std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    for (int i = 0; i < n; i++)
        record(first + i, out);
    out.close();
}
