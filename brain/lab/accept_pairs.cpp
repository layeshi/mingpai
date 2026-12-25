#include "b13.hpp"
#include "../src/b15_accept.hpp"
#include "cs_chance.hpp"
#include "practice.hpp"
#include <fstream>
using namespace mingju;
using namespace mingju::regional;
using namespace mingju::regional::sampled;
void sample(int seed, std::ofstream &out) {
    int seat = seed % 4;
    regional::Table g(false, shuffleWall(108, seed));
    while (!g.done()) {
        auto v = g.view(seat);
        auto r = opponents(g, seat);
        if (accept::offered(v)) {
            auto input = accept::encode(v);
            if (seed < 132000000 && balanceAction(v, balance::pursuit::regular).action != "HU")
                throw std::logic_error("changed baseline");
            auto take = g;
            r[seat] = "HU";
            take.advance(r);
            if (!take.done())
                throw std::logic_error("Changsha must end");
            r[seat] = "PASS";
            g.advance(r);
            Pair correction{};
            while (!g.done()) {
                observe(g, seat, correction);
                auto reply = opponents(g, seat);
                reply[seat] = balanceAction(g.view(seat), balance::pursuit::regular).action;
                g.advance(reply);
            }
            auto y = utility(g, seat), z = utility(take, seat);
            for (int i = 0; i < 8; i++)
                y[i] -= z[i];
            out.write((const char *)input.data(), sizeof(input));
            out.write((const char *)y.data(), sizeof(y));
            for (auto &a : correction)
                out.write((const char *)a.data(), sizeof(a));
            return;
        }
        r[seat] = b13(v).action;
        g.advance(r);
    }
}
int main(int argc, char **argv) {
    if (argc != 4)
        return 2;
    int first = std::stoi(argv[1]), n = std::stoi(argv[2]);
    if (first < 131900000 || n < 1 || first > 133000000 - n)
        return 2;
    std::ofstream out(argv[3], std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    for (int i = 0; i < n; i++)
        sample(first + i, out);
    out.close();
}
