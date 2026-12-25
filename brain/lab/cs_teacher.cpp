#include "b13.hpp"
#include "../src/b15_risk.hpp"
// Collect positions reached with frozen B14, and on-policy labels for legal
// responses and availability. A separate trace is used for each seat.
#include "b14.hpp"
#include "b15_cs.hpp"
#include "practice.hpp"
#include "regional.hpp"
#include "../src/b15_plans.hpp"
#include <fstream>
#include <random>
#include <stdexcept>
using namespace mingju;
using namespace mingju::regional;
namespace {
using Vec = std::array<float, 256>;
struct Step {
    Vec x;
    int seat, t, draws;
    bool hit = false;
};
void sample(int seed, bool old, std::ofstream &out) {
    const int seat = seed % 4;
    regional::Table g(false, shuffleWall(108, seed));
    vector<Step> rows;
    int draws = 0;
    while (!g.done()) {
        auto v = g.view(seat);
        Replies a;
        for (int s = 0; s < 4; s++) {
            auto w = g.view(s);
            a[s] = s == seat ? (old ? b13(w) : b14(w)).action : choose(w, -1).action;
        }
        if (v.phase == "DRAW" && v.actor == seat)
            ++draws;
        bool discard = a[seat].find("PLAY ") == 0;
        if (discard) {
            int t = parse(a[seat].substr(5));
            auto h = v.hand;
            --h[t];
            plans::Supply supply(v);
            auto z = supply.describe(v, h, v.packs);
            Vec x{};
            std::copy(z.begin(), z.end(), x.begin());
            int j = 216;
            auto add = [&](float z) { x.at(j++) = z; };
            // No private response or later action is available here.
            float r = 0, b = 0, give = 0;
            for (int s = 0; s < 4; s++)
                if (s != seat) {
                    auto y = balance::risk(v, s, t);
                    for (int k : {0, 1, 2, 5, 6, 7, 9, 12, 14, 17})
                        add(y[k]);
                    r += y[7];
                    b += y[2];
                    give += y[1];
                }
            add(v.phase == "DISCARD");
            add(supply.risk[t]);
            add(supply.draw[t]);
            add(supply.give[t]);
            add(v.visible[t] / 4.f);
            add(v.hand[t] / 4.f);
            add(t / 26.f);
            add(r / 3);
            add(b);
            add(give);
            rows.push_back({x, seat, t, draws});
        }
        g.advance(a);
        if (discard) {
            for (int s = 0; s < 4; s++)
                if (s != seat && choose(g.view(s), -1).action == "HU")
                    rows.back().hit = true;
        }
    }
    std::array<float, 16> y{};
    for (auto &p : g.transfers())
        if (p.reason != "SHOW") {
            if (p.to == seat) {
                y[0] = 1;
                y[1] = p.amount >= 6;
                y[2] = p.reason == "SELF";
                y[3] = y[1] * y[2];
            } else if (p.from == seat) {
                y[4] = p.reason != "SELF";
                y[5] = p.reason == "SELF";
                y[6] = p.amount >= 6;
            }
        }
    auto end = g.snapshot(seat);
    int mask = 0;
    for (auto p : end.packs)
        mask |= 1 << (p.tile / 9);
    for (int i = 0; i < 27; i++)
        if (end.hand[i])
            mask |= 1 << (i / 9);
    if (y[1]) {
        y[7] = !(mask & (mask - 1)) && end.tile / 9 == __builtin_ctz(mask);
        y[8] = !y[7] && !end.packs.empty();
    }
    y[9] = y[0] + 5 * y[1] + 2 * y[2] + 10 * y[3] - y[4] - y[5] - 5 * y[6];
    for (auto &row : rows) {
        y[10] = row.hit;
        y[11] = (draws - row.draws) / 15.f;
        y[12] = y[0] && draws - row.draws <= 2;
        y[13] = y[1] && draws - row.draws <= 2;
        y[14] = old;
        out.write((const char *)row.x.data(), sizeof(row.x));
        out.write((const char *)y.data(), sizeof(y));
    }
}
} // namespace
int main(int argc, char **argv) {
    if (argc != 5)
        return 2;
    int first = std::stoi(argv[2]), n = std::stoi(argv[3]);
    bool old = string(argv[1]) == "b13";
    if (!old && string(argv[1]) != "b14")
        return 2;
    std::ofstream out(argv[4], std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    for (int i = first; i < first + n; i++)
        sample(i, old, out);
    out.close();
}
