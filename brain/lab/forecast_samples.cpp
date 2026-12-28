#include "archive_profile.hpp"
// Only the supervised targets use the other seats' hands and their subsequent actions.
#include "b13.hpp"
#include "forecast.hpp"
#include "practice.hpp"
#include "regional.hpp"
#include <fstream>
#include <random>
#include <stdexcept>
using namespace mingju;
using namespace mingju::regional;
namespace {
struct Record {
    ForecastInput x;
    array<float, 6> y;
    int seat, tile, turn;
};
void generate(Changsha version, bool sc, int seed, std::ofstream &out) {
    int seat = seed % 4;
    regional::Table table(sc, shuffleWall(108, seed), version);
    std::mt19937 rng(seed + 74211);
    vector<Record> samples;
    Seats turns{};
    for (int step = 0; !table.done(); step++) {
        if (step >= 350)
            throw std::runtime_error("unfinished");
        auto v = table.view(seat);
        Replies a;
        a[seat] = b13(v).action;
        bool play = a[seat].find("PLAY ") == 0;
        int held[27], count = 0;
        if (play)
            for (int t = 0; t < 27; t++)
                if (v.hand[t])
                    held[count++] = t;
        for (int s = 0; s < 4; s++)
            if (s != seat) {
                auto other = table.view(s);
                a[s] = choose(other, other.lack[s]).action;
                if (a[s].find("PLAY ") == 0) {
                    int t = parse(a[s].substr(5));
                    for (auto &row : samples)
                        if (row.seat == s && row.tile == t && turns[s] - row.turn < 5)
                            row.y[5] = 1;
                    ++turns[s];
                }
                if (!play || v.retired[s])
                    continue;
                int t = rng() % 4 ? held[rng() % count] : int(rng() % 27);
                if (v.lack[s] == t / 9)
                    continue;
                auto h = other.hand;
                int n = h[t];
                if (n == 4)
                    continue;
                bool forced = false;
                if (sc)
                    for (int i = 0; i < 9; i++)
                        forced |= h[9 * v.lack[s] + i] != 0;
                ++h[t];
                int fan = points(h, other.packs, v.lack[s], v.gold);
                bool can = !forced && !fan && v.left[0] > 0;
                samples.push_back(
                    {forecastInput(v, s, t),
                     {float(fan > 0), float(fan > 1), float(fan >= 4), float(can && n == 3),
                      float(can && n == 2 && (sc || t % 3 != 1)), 0},
                     s,
                     t,
                     turns[s]});
            }
        table.advance(a);
    }
    for (auto &row : samples) {
        out.write(reinterpret_cast<const char *>(row.x.data()), sizeof(row.x));
        out.write(reinterpret_cast<const char *>(row.y.data()), sizeof(row.y));
    }
}
} // namespace
int main(int argc, char **argv) {
    const auto version = archiveProfile(argc, argv);
    if (argc != 5 || (string(argv[1]) != "cs" && string(argv[1]) != "sc"))
        return 2;
    int first = std::stoi(argv[2]), count = std::stoi(argv[3]);
    std::ofstream out(argv[4], std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    for (int i = 0; i < count; i++)
        generate(version, string(argv[1]) == "sc", first + i, out);
    out.close();
}
