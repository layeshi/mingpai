#include "returns.hpp"
#include "practice.hpp"
#include <fstream>
using namespace mingju;
using namespace mingju::regional;
namespace {
struct Item {
    actor::Features x;
    array<float, 8> meta;
};
void record(int seed, std::ofstream &out) {
    regional::Table g(false, shuffleWall(108, seed));
    int seat = seed % 4;
    Seats policy = actor::lineup(seed);
    vector<Item> data;
    while (!g.done()) {
        auto v = g.view(seat);
        auto r = actor::responses(g, policy);
        if (v.legal.size() > 1) {
            size_t j = actor::indexOf(v, r[seat]);
            auto x = actor::Observation(v).choices().at(j);
            data.push_back({x,
                            {float(seed - 153000000), float(seat), float(data.size()), float(j),
                             float(v.legal.size()), float(actor::kind(r[seat])), float(v.left[0]), 0}});
        }
        g.advance(r);
    }
    auto y = actor::classify(g, seat);
    for (auto &row : data) {
        row.meta[7] = g.scores()[seat];
        out.write((char *)row.x.data(), sizeof(row.x));
        out.write((char *)row.meta.data(), sizeof(row.meta));
        out.write((char *)y.data(), sizeof(y));
    }
}
} // namespace
int main(int argc, char **argv) {
    if (argc != 4)
        return 2;
    int first = std::stoi(argv[1]), n = std::stoi(argv[2]);
    if (first < 152980000 || n <= 0 || first > 153064000 - n)
        return 2;
    std::ofstream out(argv[3], std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    for (int i = 0; i < n; i++)
        record(first + i, out);
    out.close();
}
