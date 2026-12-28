#include "archive_profile.hpp"
// B14 post-discard returns with a mixture of fixed B13 playing styles.
#include "b13.hpp"
#include "b14.hpp"
#include "practice.hpp"
#include "regional.hpp"
#include <fstream>
#include <random>
#include <type_traits>
#include <stdexcept>

using namespace mingju;
using namespace mingju::regional;
namespace {
template <typename Input> struct Record {
    Input x;
    size_t entry;
};
template <typename Input> void sample(Changsha version, bool sc, int seed, std::ofstream &hand, bool refine) {
    const int seat = seed % 4;
    regional::Table table(sc, shuffleWall(108, seed), version);
    std::vector<Record<Input>> states;
    std::mt19937 rng(seed + 71400);
    constexpr Style csStyles[] = {{140, 70, 235, 20, 10, -7, -4, 0, 0, 5, 18, 2},
                                  {125, 60, 150, 30, 8, 0, -2, 0, 0, 3, 8, 1},
                                  {95, 55, 170, 10, 10, -3, -1, 0, 0, 0, 0, 1},
                                  {185, 70, 200, 30, 8, -4, -2, 0, 0, 8, 20, 1}};
    constexpr Style scStyles[] = {{350, 10, 280, 5, 7, 13, 0, 12, 46, 20, 13, 38},
                                  {260, 10, 200, 0, 5, 12, 0, 15, 50, 23, 5, 42},
                                  {180, 10, 150, 0, 6, 10, 0, 20, 50, 8, 4, 40},
                                  {225, 25, 200, 0, 8, 9, 0, 40, 40, 10, 4, 42}};
    constexpr Style initial[] = {{155, 65, 205, 20, 10, -5, -3, 0, 45, 6, 16, 2},
                                 {125, 60, 150, 30, 8, 0, -2, 0, 50, 3, 8, 1},
                                 {95, 55, 170, 10, 10, -3, -1, 0, 0, 0, 0, 1},
                                 {185, 70, 200, 30, 8, -4, -2, 0, 0, 8, 20, 1}};
    constexpr Style next[] = {{145, 60, 185, 20, 6, -4, -3, 0, 40, 4, 11, 3},
                              {125, 60, 150, 30, 8, 0, -2, 0, 50, 3, 8, 1},
                              {135, 55, 175, 10, 5, -2, -1, 0, 45, 1, 6, 2},
                              {158, 65, 175, 25, 4, -2, -3, 0, 40, 5, 12, 1}};
    auto style = (sc ? scStyles : csStyles)[(seed / 4) % 4];
    for (int step = 0; !table.done(); ++step) {
        if (step >= 350)
            throw std::runtime_error("unfinished");
        Replies a;
        auto v = table.view(seat);
        if constexpr (std::is_same_v<Input, RouteInput>)
            a[seat] = valueAction(v, style).action;
        else
            a[seat] = training::student(v, (refine ? next : initial)[(seed / 4) % 4], refine,
                                        refine ? rng() : 0)
                          .action;
        for (int s = 0; s < 4; ++s)
            if (s != seat) {
                auto other = table.view(s);
                a[s] = choose(other, other.lack[s]).action;
            }
        table.advance(a);
        if (a[seat].find("PLAY ") != 0)
            continue;
        auto h = v.hand;
        --h[parse(a[seat].substr(5))];
        bool skip = false;
        for (int i = 0; i < 27; i++)
            skip |= h[i] && i / 9 == v.lack[seat];
        for (int s = 0; s < 4 && !skip; s++)
            if (s != seat) {
                auto other = table.view(s);
                skip |= choose(other, other.lack[s]).action == "HU";
            }
        if (!skip) {
            if constexpr (std::is_same_v<Input, RouteInput>)
                states.push_back({routeInput(v, h, v.packs), table.transfers().size()});
            else
                states.push_back({training::features(v, h, v.packs), table.transfers().size()});
        }
    }
    for (auto &state : states) {
        array<float, 8> labels{};
        for (size_t i = state.entry; i < table.transfers().size(); i++) {
            const auto &p = table.transfers()[i];
            if (p.to == seat && (p.reason == "HU" || p.reason == "SELF" || p.reason == "ROB")) {
                bool big = p.big;
                labels[0] = 1;
                labels[1] = big;
                labels[2] = sc && p.amount >= 4;
                labels[3] = sc && p.amount == 8;
                labels[4] = p.reason == "SELF";
                labels[5] = p.reason == "SELF" && big;
            }
            if (p.to == seat && p.reason == "GANG")
                labels[6] += p.amount / 6.f;
            if (p.reason == "CHECK")
                labels[7] += ((p.to == seat) - (p.from == seat)) * p.amount / 4.f;
        }
        hand.write(reinterpret_cast<const char *>(state.x.data()), sizeof(state.x));
        hand.write(reinterpret_cast<const char *>(labels.data()), sizeof(labels));
    }
}
} // namespace
int main(int argc, char **argv) {
    const auto version = archiveProfile(argc, argv);
    if (argc != 5)
        return 2;
    string mode = argv[1];
    if (mode != "cs" && mode != "sc" && mode != "ahead" && mode != "refined")
        return 2;
    int first = std::stoi(argv[2]), count = std::stoi(argv[3]);
    std::ofstream out(argv[4], std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    for (int i = 0; i < count; i++)
        if (mode == "cs" || mode == "sc")
            sample<RouteInput>(version, mode == "sc", first + i, out, false);
        else
            sample<training::Ahead>(version, false, first + i, out, mode == "refined");
    out.close();
}
