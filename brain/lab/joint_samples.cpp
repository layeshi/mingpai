#include "../src/b15_completions.hpp"
#include "b13.hpp"
#include "practice.hpp"
#include <random>
#include <fstream>
using namespace mingju;
using namespace mingju::regional;
array<float, 8> response(regional::Table copy, Replies r, int seat, int t, bool sc) {
    r[seat] = "PLAY " + code(t);
    copy.advance(r);
    int winners = 0;
    bool gang = false, pung = false;
    for (int i = 0; i < 4; i++) {
        auto v = copy.view(i);
        r[i] = choose(v, v.lack[i]).action;
        winners += r[i] == "HU";
        gang |= r[i].find("GANG ") == 0 || r[i].find("BU ") == 0;
        pung |= r[i] == "PENG";
    }
    auto start = copy.transfers().size();
    copy.advance(r);
    int payable = 0, high = 0, large = 0, n = 0;
    for (auto i = start; i < copy.transfers().size(); i++) {
        auto &p = copy.transfers()[i];
        if (p.from == seat && p.reason == "HU") {
            n++;
            int amount = p.amount;
            if (!sc)
                amount = amount >= 6 ? 6 : 1;
            payable += amount;
            high += amount >= 2;
            large += amount >= 4;
        }
    }
    if (n != (sc ? winners : std::min(winners, 1)))
        throw std::logic_error("incorrect response");
    return {float(n > 0),
            float(high > 0),
            float(large > 0),
            float(!n && gang),
            float(!n && pung && !gang),
            float(n > 1),
            float(payable) / 6.f,
            float(n) / 3.f};
}
void sample(bool sc, int seed, std::ofstream &out, bool shapes) {
    int seat = seed % 4;
    std::mt19937 rng(seed + 8235);
    regional::Table g(sc, shuffleWall(108, seed));
    while (!g.done()) {
        Replies a;
        for (int s = 0; s < 4; s++) {
            auto obs = g.view(s);
            a[s] = s == seat ? b13(obs).action : choose(obs, obs.lack[s]).action;
        }
        if (a[seat].find("PLAY ") == 0) {
            auto v = g.view(seat);
            vector<int> candidates;
            for (auto &op : v.legal)
                if (op.find("PLAY ") == 0)
                    candidates.push_back(parse(op.substr(5)));
            for (int j = 0; j < 2 && !candidates.empty(); j++) {
                int pos = rng() % candidates.size(), t = candidates[pos];
                candidates[pos] = candidates.back();
                candidates.pop_back();
                auto x = shapes ? balance::completions::features(v, t) : balance::joint(v, t);
                auto y = response(g, a, seat, t, sc);
                out.write((const char *)x.data(), sizeof(x));
                out.write((const char *)y.data(), sizeof(y));
            }
        }
        g.advance(a);
    }
}
int main(int argc, char **argv) {
    bool shapes = argc == 6 && string(argv[1]) == "shapes";
    if (shapes) {
        --argc;
        ++argv;
    }
    if (argc != 5 || (string(argv[1]) != "cs" && string(argv[1]) != "sc"))
        return 2;
    int first = std::stoi(argv[2]), n = std::stoi(argv[3]);
    if (first < 121800000 || n < 1 || first > 124000000 - n)
        return 2;
    std::ofstream out(argv[4], std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    for (int i = first; i < first + n; i++)
        sample(string(argv[1]) == "sc", i, out, shapes);
}
