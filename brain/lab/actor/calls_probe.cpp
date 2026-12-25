#include "returns.hpp"
#include "practice.hpp"
#include <iostream>
using namespace mingju;
using namespace mingju::regional;
int main() {
    vector<Balance> arms;
    for (int mode : {0, 4, 5, 6}) {
        Balance w{6, mode};
        w[23] = 794;
        arms.push_back(w);
    }
    array<int, 4> changed{};
    int checked = 0;
    for (int seed = 153180000; seed < 153180128; seed++) {
        int seat = seed % 4;
        regional::Table g(false, shuffleWall(108, seed));
        auto pool = actor::lineup(seed);
        while (!g.done()) {
            auto v = g.view(seat);
            auto reply = actor::responses(g, pool);
            if (v.legal.size() > 1) {
                checked++;
                auto a = balanceMoves(v, arms);
                if (a.size() != 4 || a[0] != reply[seat])
                    throw std::logic_error("different reference");
                for (int j = 1; j <= 3; j++)
                    if (a[j] != a[0]) {
                        if (v.phase != "PLAY" || a[0] != "PASS" || !balance::width::call(a[j]) ||
                            (j == 2 && a[j] != "PENG") || (j == 3 && a[j] == "PENG"))
                            throw std::logic_error("out-of-scope switch");
                        actor::indexOf(v, a[j]);
                        changed[j]++;
                    }
            }
            g.advance(reply);
        }
    }
    std::cout << checked << " " << changed[1] << " " << changed[2] << " " << changed[3] << "\n";
    return !changed[2] || !changed[3];
}
