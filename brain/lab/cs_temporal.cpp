#include "../src/b15_expert_rank.hpp"
#include "cs_outcome.hpp"
#include "practice.hpp"
#include <fstream>
using namespace mingju;
using namespace mingju::regional;
using namespace mingju::regional::sampled;
namespace expert = mingju::regional::balance::experts;

void collect(int seed, std::ofstream &out) {
    int seat = seed % 4;
    regional::Table g(false, shuffleWall(108, seed));
    vector<expert::Input> history;
    Balance teacher{6, 100, 55, 180, 220, 15};
    teacher[23] = 431;
    while (!g.done()) {
        auto a = opponents(g, seat);
        auto v = g.view(seat);
        if (v.legal.size() == 1)
            a[seat] = v.legal.front();
        else if (v.phase == "START" || std::find(v.legal.begin(), v.legal.end(), "HU") != v.legal.end())
            a[seat] = b14(v).action;
        else {
            expert::Input selected{};
            a[seat] = expert::rank(v, {teacher}, &selected).front();
            if (selected[43] < 0 || selected[43] > 1.1f)
                throw std::logic_error("invalid hand record");
            history.push_back(selected);
        }
        if (seed < 120000000 && a[seat] != balanceAction(v, teacher).action)
            throw std::logic_error("choice mismatch");
        g.advance(a);
    }
    auto y = utility(g, seat);
    for (size_t i = 0; i < history.size(); i++) {
        out.write((const char *)history[i].data(), sizeof(history[i]));
        out.write((const char *)y.data(), sizeof(y));
        float left = history.size() - 1 - i;
        out.write((const char *)&left, sizeof(left));
    }
}
int main(int argc, char **argv) {
    if (argc != 4)
        return 2;
    int first = std::stoi(argv[1]), count = std::stoi(argv[2]);
    if (first < 119900000 || count <= 0 || first > 121000000 - count)
        return 2;
    std::ofstream out(argv[3], std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    for (int i = first; i < first + count; i++)
        collect(i, out);
    out.close();
}
