#include "attack.hpp"
#include "practice.hpp"
#include "regional.hpp"
#include <algorithm>
#include <numeric>
#include <sstream>
#include <stdexcept>
using namespace mingju;
using namespace mingju::mcr;
namespace {
void check(bool ok, const char *why) {
    if (!ok) throw std::logic_error(why);
}

void waits() {
    View v{};
    v.phase = "DRAW";
    v.tile = 27;
    for (int t : {0, 1, 2, 3, 4, 5, 13, 13, 15, 16, 17, 21, 22, 27})
        ++v.hand[t];
    for (int i = 0; i < 34; ++i)
        if (v.hand[i]) v.legal.push_back("PLAY " + code(i));
    auto a = attack(v, true, -1);
    check(a.action == "PLAY F1", "discard east");
    check(a.reason.find("自摸听口未见 4 张") != string::npos, "eight fan");
    v.visible[23] = 4;
    auto dead = attack(v, true, -1);
    check(dead.action != a.action || dead.reason.find("自摸听口未见 0 张") != string::npos,
          "no live six bamboo");
    v.legal.push_back("HU");
    check(attack(v, true, -1).action == "HU", "legal win");
}

void robbedUpgrade() {
    regional::Table table(true, shuffleWall(108, 730272));
    bool robbed = false;
    for (int step = 0; !table.done(); ++step) {
        check(step < 300, "unfinished");
        Replies replies;
        for (int s = 0; s < 4; ++s) {
            auto v = table.view(s);
            int tiles = std::accumulate(v.hand.begin(), v.hand.end(), 0) + 3 * v.packs.size();
            bool extra =
                s == v.actor && (v.phase == "DRAW" || v.phase == "DISCARD" || v.phase == "ROB");
            if (!table.retired(s)) check(tiles == 13 + extra, "tile count after rob");
            replies[s] =
                (s == 3 ? attack(v, false, table.lack(s)) : regional::choose(v, table.lack(s))).action;
        }
        bool rob = table.view(2).phase == "ROB" && replies[1] == "HU";
        table.advance(replies);
        if (rob) {
            auto v = table.view(2);
            check(v.visible[14] == 4 && !v.hand[14], "robbed B6");
            check(std::any_of(v.packs.begin(), v.packs.end(),
                              [](auto p) { return p.type == 2 && p.tile == 14; }),
                  "keep pung");
            robbed = true;
        }
    }
    check(robbed, "rob scenario");
}
} // namespace
int main() {
    waits();
    View risk{};
    risk.discarded[1].fill(1);
    risk.discarded[1][4] = 0;
    int high = exposure(risk, 1, 4, false);
    risk.discarded[1][4] = 1;
    check(high > exposure(risk, 1, 4, false), "previous discard");
    risk.lack[1] = 0;
    check(!exposure(risk, 1, 4, false), "missing suit");
    risk.retired[1] = true;
    check(!exposure(risk, 1, 12, false), "retired");
    robbedUpgrade();
    for (int policy : {10, 11})
    for (string rule : {"mcr-v1", "cs-v1", "sc-v1"}) {
        string req = rule + " 183 " + std::to_string(policy) + "\n";
        for (int i = 0;; ++i) {
            check(i < 100, "practice loop");
            auto answer = practice(req);
            check(answer == practice(req), "replay");
            if (answer.find("END|") == 0) break;
            std::istringstream fields(answer);
            string action;
            for (int j = 0; j < 4; ++j)
                check(bool(std::getline(fields, action, '|')), "practice reply");
            check(!action.empty(), "practice suggestion");
            req += action + "\n";
        }
    }
}
