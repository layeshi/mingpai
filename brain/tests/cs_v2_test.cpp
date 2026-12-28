#include "../lab/cs_v2/policy.hpp"
#include "practice.hpp"
#include "regional.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>

using namespace mingju;
using namespace mingju::regional;
namespace {
void require(bool ok) {
    if (!ok)
        throw std::logic_error("CS2 policy mismatch");
}
void parity(const char *fixture) {
    std::ifstream in(fixture, std::ios::binary);
    float worst = 0;
    for (int i = 0; i < 1024; ++i) {
        array<float, 256> x;
        array<float, 8> expected;
        in.read(reinterpret_cast<char *>(x.data()), sizeof(x));
        in.read(reinterpret_cast<char *>(expected.data()), sizeof(expected));
        require(in.good());
        auto actual = gold::logits(x);
        for (size_t j = 0; j < actual.size(); ++j) {
            auto error = std::abs(expected[j] - actual[j]);
            require(std::isfinite(error) && error < .001f);
            worst = std::max(worst, error);
        }
    }
    require(in.peek() == EOF);
    std::cout << "1024 rows, maximum absolute logit error " << worst << "\n";
}
} // namespace
int main(int argc, char **argv) {
    if (argc == 2)
        parity(argv[1]);
    int decisions = 0;
    for (int seed = 9310; seed < 9342; ++seed) {
        auto w = shuffleWall(108, seed);
        regional::Table a(false, w, Changsha::Gold);
        std::reverse(w.begin() + 16, w.begin() + 32);
        regional::Table b(false, w, Changsha::Gold);
        int seat = seed % 4;
        while (!a.done() && a.view(seat).left[0] > 34) {
            auto x = a.view(seat), y = b.view(seat);
            require(x.hand == y.hand && x.visible == y.visible && x.legal == y.legal);
            auto pick = gold::play(x).action;
            require(pick == gold::play(y).action);
            if (x.legal.size() > 1)
                ++decisions;
            Replies r;
            for (int s = 0; s < 4; ++s)
                r[s] = s == seat ? pick : choose(a.view(s), -1).action;
            // A committed OPEN would reveal a dice roll, which can legitimately differ.
            if (r[seat].find("OPEN ") == 0)
                break;
            a.advance(r);
            b.advance(r);
        }
    }
    require(decisions >= 100);
    std::cout << decisions << " matched choices with hidden tiles reordered\n";
}
