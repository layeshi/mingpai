// Replay only the common prefix. Classify the first difference before reading any outcome.
#include "b14.hpp"
#include "b15.hpp"
#include "practice.hpp"
#include "regional.hpp"
#include <algorithm>
#include <iostream>
#include <stdexcept>
using namespace mingju;
using namespace mingju::regional;
namespace {
string kind(const string &a) { return a.substr(0, a.find(' ')); }
struct Discard {
    int majority = 0, pair = 0, eye = 0, terminal = 0;
    Discard(const View &v, const string &a) {
        if (kind(a) != "PLAY")
            return;
        int t = parse(a.substr(5));
        int by[3]{};
        for (int k = 0; k < 27; k++)
            by[k / 9] += v.hand[k];
        for (auto &p : v.packs) {
            if (p.tile / 9 != t / 9) {
                by[t / 9] = -50;
                break;
            }
            by[p.tile / 9] += 3;
        }
        majority = by[t / 9] >= 7 && by[t / 9] == *std::max_element(by, by + 3);
        pair = v.hand[t] >= 2;
        eye = t % 3 == 1;
        terminal = t % 9 == 0 || t % 9 == 8;
    }
};
void replay(int seed, int seat) {
    Balance base{6, 3, 100, 600, 0, 0, 100};
    base[23] = 691;
    regional::Table g(false, shuffleWall(108, seed));
    int step = 0;
    std::cout << seed << " " << seat << " ";
    while (!g.done()) {
        auto v = g.view(seat);
        string a = b14(v).action, b = balanceAction(v, base).action;
        if (a != b) {
            Discard x(v, a), y(v, b);
            std::cout << v.phase << " " << kind(a) << " " << kind(b) << " " << v.left[0] << " "
                      << v.packs.size() << " " << y.majority - x.majority << " " << y.pair - x.pair
                      << " " << y.eye - x.eye << " " << y.terminal - x.terminal << " "
                      << (v.fan.total >= 6) << "\n";
            return;
        }
        Replies r;
        for (int s = 0; s < 4; s++)
            r[s] = s == seat ? b : choose(g.view(s), -1).action;
        g.advance(r);
        if (++step > 350)
            throw std::logic_error("stuck");
    }
    std::cout << "SAME SAME SAME 0 0 0 0 0 0 0\n";
}
} // namespace
int main(int argc, char **argv) {
    if (argc != 3)
        return 2;
    int first = std::stoi(argv[1]), n = std::stoi(argv[2]);
    if (first < 180000000 || n < 1 || first > 200000000 - n)
        return 2;
    for (int i = 0; i < n; i++)
        for (int s = 0; s < 4; s++)
            replay(first + i, s);
}
