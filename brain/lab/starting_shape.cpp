// Offline diagnostic. Derive each category from that seat's initial hand alone.
#include "practice.hpp"
#include "regional.hpp"
#include <algorithm>
#include <iostream>
using namespace mingju;
int main(int argc, char **argv) {
    if (argc != 3)
        return 2;
    int first = std::stoi(argv[1]), n = std::stoi(argv[2]);
    if (first < 180000000 || n < 1 || first > 200000000 - n)
        return 2;
    for (int seed = first; seed < first + n; seed++) {
        regional::Table g(false, shuffleWall(108, seed));
        for (int s = 0; s < 4; s++) {
            auto v = g.view(s);
            int suit[3]{}, pairs = 0, trip = 0, jiang = 0;
            for (int k = 0; k < 27; k++) {
                suit[k / 9] += v.hand[k];
                pairs += v.hand[k] >= 2;
                trip += v.hand[k] >= 3;
                jiang += (k % 3 == 1 && v.hand[k] >= 2);
            }
            std::cout << seed << " " << s << " " << pairs << " " << trip << " " << jiang << " "
                      << *std::max_element(suit, suit + 3) << "\n";
        }
    }
}
