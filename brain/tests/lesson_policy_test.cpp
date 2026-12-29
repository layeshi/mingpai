// Offline diagnostic. Re-deal previously opened walls, then compare the same
// strategy on a legal seat view versus the legacy lesson projection. The game
// is advanced by B11 alone. Never send a simulated view to the lesson server.
#include "attack.hpp"
#include "regional.hpp"
#include "../lab/b15_sichuan.hpp"
#include "../lab/cs_v2/policy.hpp"
#include <algorithm>
#include <iostream>
#include <stdexcept>

using namespace mingju;
using namespace mingju::mcr;

struct Audit {
    int games = 0, comparable = 0, different = 0, mismatch = 0, affected = 0;

    void evaluate(const vector<int> &wall, bool sc) {
        regional::Table g(sc, wall, regional::Changsha::Gold);
        int prior = different;
        for (int step = 0; !g.done(); ++step) {
            if (step >= 350) throw std::runtime_error("game did not finish");
            Replies r;
            for (int seat = 0; seat < 4; ++seat) {
                auto v = g.view(seat);
                r[seat] = attack(v, false, v.lack[seat], true).action;
                if (seat != 0 || v.actor != seat || v.legal.size() < 2 ||
                    (v.phase != "DRAW" && v.phase != "DISCARD") ||
                    !std::all_of(v.legal.begin(), v.legal.end(), [](auto &s) { return s.find("PLAY ") == 0; }) ||
                    (!sc && std::any_of(v.packs.begin(), v.packs.end(), [](auto &p) { return p.type == 3; })))
                    continue;
                View narrow{};
                narrow.phase = "DISCARD";
                narrow.gold = !sc;
                narrow.tile = -1;
                narrow.lack[0] = v.lack[0];
                narrow.packs = v.packs;
                for (auto &pack : narrow.packs) pack.offer = 1;
                narrow.hand = v.hand;
                narrow.visible = v.visible;
                regional::appendDiscards(narrow, narrow.lack[0]);
                if (narrow.legal != v.legal) {
                    ++mismatch;
                    continue;
                }
                const auto policy = sc ? regional::b15Sichuan : regional::gold::play;
                auto full = policy(v).action, projected = policy(narrow).action;
                for (auto &a : {full, projected})
                    if (std::find(v.legal.begin(), v.legal.end(), a) == v.legal.end())
                        throw std::runtime_error("illegal action");
                ++comparable;
                different += full != projected;
            }
            g.advance(r);
        }
        ++games;
        affected += different != prior;
    }
    void print() const {
        if (!comparable) throw std::runtime_error("no ordinary discard");
        std::cout << "{\"games\":" << games << ",\"comparable\":" << comparable
                  << ",\"different\":" << different << ",\"affected\":" << affected
                  << ",\"legal_mismatch\":" << mismatch << "}";
    }
};

int main() {
    Audit cs, sc;
    int tile;
    while (std::cin >> tile) {
        vector<int> wall{tile};
        Counts counts{};
        while (wall.size() < 108) {
            if (!(std::cin >> tile)) throw std::runtime_error("incomplete wall");
            wall.push_back(tile);
        }
        for (int t : wall)
            if (t < 0 || t >= 27 || ++counts[t] > 4) throw std::runtime_error("invalid wall");
        cs.evaluate(wall, false);
        sc.evaluate(wall, true);
    }
    std::cout << "{\"cs-v2/CS2\":";
    cs.print();
    std::cout << ",\"sc-v1/B15\":";
    sc.print();
    std::cout << "}\n";
}
