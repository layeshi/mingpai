// One ordinary regional discard from the wearer's observation only.
// No game, shuffling, selected action, hidden cards or wall can be supplied.
#include "attack.hpp"
#include "regional.hpp"
#include <algorithm>
#include <iostream>
#include <numeric>
#include <stdexcept>

using namespace mingju;
using namespace mingju::mcr;

static void require(bool condition) {
    if (!condition) throw std::invalid_argument("invalid view");
}

static void compare() {
    string rule, group;
    int missing;
    require(bool(std::cin >> rule >> missing));
    const bool sc = rule == "sc-v1";
    require(sc ? missing >= 0 && missing < 3 : (rule == "cs-v1" || rule == "cs-v2") && missing == -1);
    View v{};
    v.phase = "DISCARD";
    v.gold = rule == "cs-v2";
    v.lack[0] = missing;
    v.tile = -1;
    Seats packs{};
    while (std::cin >> group) {
        const char zone = group[0];
        require(group.size() >= 4 && group.size() % 2 == 0 && group[1] >= '0' && group[1] <= '3');
        int seat = group[1] - '0';
        require((zone == 'H' && seat == 0) || zone == 'R' || zone == 'M');
        vector<int> ids;
        for (size_t i = 2; i < group.size(); i += 2) {
            int t = parse(group.substr(i, 2));
            require(t < 27);
            ++(zone == 'H' ? v.hand : v.visible)[t];
            require(v.hand[t] + v.visible[t] <= 4);
            ids.push_back(t);
        }
        if (zone != 'M') continue;
        require(++packs[seat] <= 4 && (ids.size() == 3 || ids.size() == 4));
        std::sort(ids.begin(), ids.end());
        bool same = ids.front() == ids.back();
        require(same || (!sc && ids.size() == 3 && ids[0] / 9 == ids[2] / 9 &&
                         ids[0] + 1 == ids[1] && ids[1] + 1 == ids[2]));
        if (seat != 0) continue;
        require(ids[0] / 9 != missing);
        // A Changsha kong can lock subsequent plays. The camera cannot
        // establish whether this was a supplement or a declaration.
        require(sc || ids.size() != 4);
        v.packs.push_back({same ? (ids.size() == 4 ? 3 : 2) : 1, ids[1], 1});
    }
    require(std::accumulate(v.hand.begin(), v.hand.end(), 0) + 3 * packs[0] == 14);
    regional::appendDiscards(v, missing);
    auto choice = attack(v, false, missing);
    std::cout << choice.action.substr(5) << '\n';
    for (const auto &action : v.legal) {
        auto tile = action.substr(5);
        auto info = discardInfo(v, missing, parse(tile));
        std::cout << tile << ' ' << info.distance;
        for (int i = 0; i < 27; ++i)
            if (info.draws[i]) std::cout << ' ' << code(i) << ' ' << info.draws[i];
        std::cout << '\n';
    }
}

int main() {
    try {
        compare();
    } catch (const std::exception &) {
        return 1;
    }
}
