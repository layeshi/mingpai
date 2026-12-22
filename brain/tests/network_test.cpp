#include "practice.hpp"
#include <iostream>
#include <set>
#include <stdexcept>
using namespace mingju::mcr;
#define CHECK(x)                                                                                        \
    if (!(x)) throw std::logic_error(#x)
int main() {
    View v{};
    std::set<int> ids;
    for (auto a : {"PASS", "HU"})
        ids.insert(actionId(v, a));
    for (int t = 0; t < 34; t++) {
        v.tile = t;
        for (string a : {"PLAY " + code(t), "GANG " + code(t), "BUGANG " + code(t), string("GANG"),
                         string("PENG W1")})
            ids.insert(actionId(v, a));
        if (t < 27 && t % 9 >= 1 && t % 9 <= 7)
            for (int j = t - 1; j <= t + 1; j++) {
                v.tile = j;
                ids.insert(actionId(v, "CHI " + code(t) + " W1"));
            }
    }
    CHECK(ids.size() == 235 && *ids.begin() == 0 && *ids.rbegin() == 234);
    bool rejected = false;
    try {
        actionId(v, "UNKNOWN B1");
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    CHECK(rejected);
    auto answer = mingju::practice("mcr-v1 9 5", "/missing-model");
    CHECK(answer.find("fallback") != string::npos);
    rejected = false;
    try {
        mingju::practice("cs-v1 9 5");
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    CHECK(rejected);
    std::cout << "235 ids, unknown action, missing model and version mismatch passed\n";
}
