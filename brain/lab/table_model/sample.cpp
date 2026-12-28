#include "observation.hpp"
#include "../actor/returns.hpp"
#include "practice.hpp"
#include <fstream>
using namespace mingju;
using namespace mingju::regional;
namespace {
using Labels = array<array<array<float, 8>, 27>, 3>;
int offer(View u, int t, bool check) {
    u.actor = u.seat;
    u.phase = u.request = "DRAW";
    --u.left[0];
    u.tile = t;
    ++u.hand[t];
    u.legal.clear();
    if (points(u.hand, u.packs, -1))
        u.legal.push_back("HU");
    for (int i = 0; i < 27; i++)
        if (u.hand[i])
            u.legal.push_back("PLAY " + code(i));
    if (u.left[0] > 0) {
        for (int i = 0; i < 27; i++)
            if (u.hand[i] == 4)
                u.legal.push_back("BU " + code(i));
        for (auto &p : u.packs)
            if (p.type == 2 && u.hand[p.tile])
                u.legal.push_back("BU " + code(p.tile));
    }
    auto op = choose(u, -1).action;
    if (check)
        actor::indexOf(u, op);
    return op.find("PLAY ") == 0 ? parse(op.substr(5)) : -1;
}
// Only this training path looks at the other seats. Never called by an action scorer.
Labels label(const regional::Table &g, const View &v, bool check) {
    Labels y{};
    Counts stock{};
    array<View, 3> u;
    for (int t = 0; t < 27; t++)
        stock[t] = 4 - v.hand[t] - v.visible[t];
    for (int r = 0; r < 3; r++) {
        int s = (v.seat + 1 + r) % 4;
        u[r] = g.view(s);
        for (int t = 0; t < 27; t++) {
            int n = u[r].hand[t] - g.revealed(s)[t];
            if (n < 0 || (stock[t] -= n) < 0)
                throw std::logic_error("stock");
            y[r][t][0] = n;
        }
    }
    int n = v.left[0] + (v.gold ? 0 : 2);
    if (std::accumulate(stock.begin(), stock.end(), 0) != n)
        throw std::logic_error("size");
    for (int r = 0; r < 3; r++) {
        auto &h = u[r].hand;
        auto mask = waits::State(h, u[r].packs).masks();
        for (int t = 0; t < 27; t++) {
            if (h[t] + v.exposed[u[r].seat][t] >= 4) {
                mask.win &= ~(1u << t);
                mask.high &= ~(1u << t);
            }
            if (check && h[t] + v.exposed[u[r].seat][t] < 4) {
                auto hand = h;
                ++hand[t];
                int q = points(hand, u[r].packs, -1);
                if ((q > 0) != bool(mask.win & (1u << t)) || (q == 6) != bool(mask.high & (1u << t)))
                    throw std::logic_error("incorrect wait");
            }
            if (stock[t]) {
                int d = offer(u[r], t, check);
                if (d >= 0)
                    y[r][d][5] += float(stock[t]) / n;
            }
        }
        for (int t = 0; t < 27; t++) {
            auto &a = y[r][t];
            a[1] = (mask.win >> t) & 1;
            a[2] = (mask.high >> t) & 1;
            a[3] = mask.win != 0;
            a[4] = mask.high != 0;
            a[6] = h[t] >= 2;
            a[7] = stock[t];
        }
    }
    return y;
}
void record(int seed, std::ofstream &out) {
    int seat = seed % 4;
    std::mt19937 rng(seed + 751231);
    int limit = 1 + rng() % 54;
    auto policy = actor::lineup(seed);
    policy[seat] = rng() % 5 ? 2 : 5;
    regional::Table g(false, shuffleWall(108, seed));
    while (!g.done()) {
        auto v = g.view(seat);
        if (v.actor == seat && (v.phase == "DRAW" || v.phase == "DISCARD") && v.legal.size() > 1 &&
            v.fan.total <= 0 && v.left[0] <= limit && v.left[0] > 0) {
            auto x = tablemodel::encode(v);
            auto y = label(g, v, seed < 153600000);
            array<float, 8> m{float(seed - 153600000), float(seat), float(v.left[0]),
                              float(policy[seat]), float(v.river.size)};
            for (int r = 0; r < 3; r++)
                m[5 + r] = policy[(seat + r + 1) % 4];
            out.write((char *)m.data(), sizeof(m));
            out.write((char *)x.data(), sizeof(x));
            out.write((char *)y.data(), sizeof(y));
            return;
        }
        g.advance(actor::responses(g, policy));
    }
}
} // namespace
int main(int argc, char **argv) {
    if (argc != 4)
        return 2;
    int first = std::stoi(argv[1]), n = std::stoi(argv[2]);
    if (first < 153590000 || n < 1 || first > 153696000 - n)
        return 2;
    std::ofstream out(argv[3], std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    for (int i = 0; i < n; i++)
        record(first + i, out);
    out.close();
}
