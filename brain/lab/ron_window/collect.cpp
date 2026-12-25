// Account for public high waits, actual offers and final payments separately.
#include "../switching/switch.hpp"
#include "../cs_outcome.hpp"
#include "practice.hpp"
#include <chrono>
#include <fstream>
using namespace mingju;
using namespace mingju::regional;
namespace {
using Clock = std::chrono::steady_clock;
using Row = array<float, 32>;
struct Wait {
    int types = 0, copies = 0;
    bool offered = false;
    Wait(const View &v, int discard = -1, bool reaction = false) {
        auto h = v.hand;
        if (discard >= 0)
            --h.at(discard);
        auto mask = waits::State(h, v.packs).masks().high;
        offered = reaction && (mask & (1u << v.tile));
        for (unsigned bits = mask; bits; bits &= bits - 1) {
            int t = __builtin_ctz(bits);
            // A discarded tile has left the hand but has become visible.
            int n = 4 - v.hand[t] - v.visible[t];
            if (reaction && t == v.tile && v.phase == "PLAY")
                ++n;
            if (n <= 0)
                continue;
            types++;
            copies += n;
        }
    }
};
void check(Clock::time_point start) {
    if (Clock::now() - start >= std::chrono::milliseconds(500))
        throw std::runtime_error("decision timeout");
}
Row play(int seed, int k) {
    int seat = seed % 4;
    regional::Table g(false, shuffleWall(108, seed));
    Row row{float(seed - 157260000), float(seat), float(k)};
    bool previous = false;
    while (!g.done()) {
        auto start = Clock::now();
        auto v = g.view(seat);
        auto r = sampled::opponents(g, seat);
        auto a = r[seat] = k == 2 ? actor::historical(v, 3) : switching::policy(v, k == 1);
        check(start);
        bool played = a.find("PLAY ") == 0;
        bool reaction = v.actor != seat && (v.phase == "PLAY" || v.phase == "ROB");
        bool highOffer = false;
        if (played) {
            Wait w(v, parse(a.substr(5)));
            row[3]++;
            if (w.types) {
                row[4]++;
                row[5] += w.types;
                row[6] += w.copies;
                if (!row[7]) {
                    row[7] = 1;
                    row[8] = v.left[0];
                }
            }
            if (v.fan.total <= 0) {
                int top = 0, width = 0;
                for (auto &op : v.legal)
                    if (op.find("PLAY ") == 0) {
                        Wait u(v, parse(op.substr(5)));
                        top = std::max(top, u.copies);
                        width = std::max(width, u.types);
                    }
                row[9] += top > 0 && !w.types;
                row[10] += w.types > 0 && top > w.copies;
                row[11] += w.types > 0 && width > w.types;
                row[12] += previous && top > 0 && !w.types;
            }
            previous = w.types > 0;
        }
        if (reaction) {
            Wait w(v, -1, true);
            if (w.offered != (v.fan.total == 6))
                throw std::logic_error("high wait mismatch");
            if (v.phase == "PLAY") {
                row[13]++;
                if (w.types) {
                    row[14]++;
                    row[15] += w.copies;
                    row[16] += w.types;
                }
            }
            highOffer = w.offered;
            if (highOffer) {
                row[17]++;
                row[18] += a == "HU";
                row[19] += v.phase == "ROB";
                if (!row[20]) {
                    row[20] = 1;
                    row[21] = v.left[0];
                }
            }
        }
        if (v.actor == seat && v.phase == "DRAW" && v.fan.total == 6) {
            row[22]++;
            row[23] += a == "HU";
        }
        g.advance(r);
        if (highOffer && a == "HU") {
            if (!g.done())
                throw std::logic_error("claimed without settlement");
            auto y = sampled::utility(g, seat);
            row[24] += !y[1];
        }
    }
    auto y = sampled::utility(g, seat);
    row[25] = g.scores()[seat];
    row[26] = y[1];
    row[27] = y[2] - y[6];
    row[28] = y[6];
    row[29] = y[3];
    row[30] = y[4] == 6;
    for (auto &p : g.transfers())
        if (p.from == seat && (p.reason == "HU" || p.reason == "ROB"))
            row[31] += p.amount;
    if (row[18] - row[24] != row[27] || row[23] != row[28])
        throw std::logic_error("offer mismatch");
    return row;
}
} // namespace
int main(int argc, char **argv) {
    if (argc != 4)
        return 2;
    int first = std::stoi(argv[1]), n = std::stoi(argv[2]);
    if (first < 157260000 || n <= 0 || first > 157350000 - n)
        return 2;
    std::ofstream out(argv[3], std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    for (int i = 0; i < n; i++)
        for (int k = 0; k < 3; k++) {
            auto row = play(first + i, k);
            out.write((const char *)row.data(), sizeof(row));
        }
    out.close();
}
