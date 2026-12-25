#include "distance.hpp"
#include "../actor/returns.hpp"
#include "practice.hpp"
#include <fstream>
using namespace mingju;
using namespace mingju::regional;
using Row = array<float, 24>;
void game(int seed, int k, std::ofstream &out) {
    int seat = seed % 4;
    regional::Table g(false, shuffleWall(108, seed));
    vector<Row> rows;
    int moves = 0;
    while (!g.done()) {
        auto v = g.view(seat);
        auto r = sampled::opponents(g, seat);
        r[seat] = balanceAction(v, k ? reach::normal : actor::routes).action;
        if (reach::eligible(v)) {
            reach::Decision q(v, r[seat], seed < 153300000);
            auto &a = q.metric[q.chosen], &b = q.metric[q.other];
            rows.push_back({float(seed - 153300000), float(seat), float(k), float(moves++),
                            float(v.left[0]), float(v.packs.size()), float(actor::kind(r[seat])),
                            float(actor::kind(v.legal[q.other])), float(a.steps), float(q.best),
                            float(a.family), float(b.family), a.strength, b.strength, q.risk, q.prior,
                            q.extra, float(v.phase == "DISCARD")});
        }
        g.advance(r);
    }
    auto y = sampled::utility(g, seat);
    for (auto &r : rows) {
        r[18] = g.scores()[seat];
        for (int j = 0; j < 5; j++)
            r[19 + j] = y[j];
        out.write((char *)r.data(), sizeof(r));
    }
}
int main(int argc, char **argv) {
    if (argc != 4)
        return 2;
    int first = std::stoi(argv[1]), n = std::stoi(argv[2]);
    if (first < 153290000 || n < 1 || first > 153308000 - n)
        return 2;
    std::ofstream out(argv[3], std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    for (int i = 0; i < n; i++)
        for (int k = 0; k < 2; k++)
            game(first + i, k, out);
    out.close();
}
