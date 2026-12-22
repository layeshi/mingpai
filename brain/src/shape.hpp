#pragma once
#include <array>
#include <string>
#include <unordered_map>

namespace mingju {
using Counts = std::array<int, 34>;
std::string label(int tile);

class Shape {
    // Maximum retained tiles for each (number of groups, number of pairs).
    using Scores = std::array<std::array<int, 2>, 5>;
    std::unordered_map<int, Scores> cache_;
    const Scores& suit(const int* counts, bool honors);
public:
    int shanten(const Counts& hand);
    std::string report(const Counts& hand, const Counts& known, bool discard);
};
}
