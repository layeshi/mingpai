#include "input.hpp"
#include "../actor/returns.hpp"
#include "practice.hpp"
#include <fstream>
using namespace mingju;
using namespace mingju::regional;
namespace {
struct Sequence {
    array<int, 27> kind{};
    array<int, 27> when{};
    int win = 0, step = 0, tile = -1;
};
Sequence first(regional::Table g, const Seats &lineup, int seat, const Replies &initial, bool accept) {
    g.advance(initial);
    Sequence seen;
    int turn = 0, step = 0;
    while (!g.done()) {
        if (++step > 350)
            throw std::logic_error("continuation");
        auto v = g.view(seat);
        Replies r;
        for (int s = 0; s < 4; s++)
            if (s != seat)
                r[s] = actor::historical(g.view(s), lineup[s]);
        bool own = v.actor == seat && v.phase == "DRAW";
        bool offered = v.actor != seat && (v.phase == "PLAY" || v.phase == "ROB");
        if (offered)
            for (int s = (v.actor + 1) % 4; s != seat; s = (s + 1) % 4)
                if (r[s] == "HU")
                    offered = false;
        int k = 1 + 2 * (turn >= 2) + 2 * (turn >= 5) + int(!own);
        if ((own || offered) && !seen.kind.at(v.tile)) {
            seen.kind[v.tile] = k;
            seen.when[v.tile] = step;
        }
        bool can = std::find(v.legal.begin(), v.legal.end(), "HU") != v.legal.end();
        bool take = (own || offered) && can;
        if (take && !seen.win) {
            seen.win = k;
            seen.step = step;
            seen.tile = v.tile;
        }
        r[seat] = accept && take ? "HU" : own ? "PLAY " + code(v.tile) : "PASS";
        actor::indexOf(v, r[seat]);
        g.advance(r);
        turn += own;
    }
    auto y = sampled::utility(g, seat);
    if (accept && (bool(seen.win) != bool(y[1]) || (seen.win && (seen.win % 2) != int(y[5]))))
        throw std::logic_error("seat priority");
    int fallback = y[3] ? 7 : y[7] ? 8 : 0;
    for (auto &k : seen.kind)
        if (!k)
            k = fallback;
    return seen;
}
void game(int seed, std::ofstream &out) {
    std::mt19937 gen(seed + 9261);
    int seat = seed % 4, threshold = gen() % 14;
    Seats policy{};
    if (gen() % 5 == 0) {
        int s = (seat + 1 + gen() % 3) % 4;
        policy[s] = 2 + gen() % 2;
    }
    policy[seat] = gen() % 2 ? 5 : 2 + gen() % 2;
    regional::Table g(false, shuffleWall(108, seed));
    while (!g.done()) {
        auto v = g.view(seat);
        auto r = actor::responses(g, policy);
        if (r[seat].find("PLAY ") == 0 && threshold-- == 0) {
            int d = parse(r[seat].substr(5));
            auto h = v.hand;
            --h.at(d);
            unsigned win = waits::State(h, v.packs).masks().win;
            auto events = first(g, policy, seat, r, false);
            if (seed < 153400000) {
                auto actual = first(g, policy, seat, r, true);
                if (events.win != actual.win || events.step != actual.step ||
                    events.tile != actual.tile)
                    throw std::logic_error("hold trajectory");
                int earliest = 400;
                for (int t = 0; t < 27; t++)
                    if (events.when[t] && (win & (1u << t)))
                        earliest = std::min(earliest, events.when[t]);
                if (earliest != (actual.win ? actual.step : 400))
                    throw std::logic_error("first live tile");
            }
            arrival::Inputs input(v);
            auto risk = balance::jointPrediction(v, r[seat]);
            for (int t = 0; t < 27; t++) {
                auto row = input.encode(t, d, risk);
                array<float, 8> label{float(seed - 153400000),
                                      float(seat),
                                      float(t),
                                      float(d),
                                      float(events.kind[t]),
                                      float(events.when[t]),
                                      float(events.win),
                                      float(events.tile)};
                out.write((char *)row.data(), sizeof(row));
                out.write((char *)label.data(), sizeof(label));
            }
            return;
        }
        g.advance(r);
    }
}
} // namespace
int main(int argc, char **argv) {
    if (argc != 4)
        return 2;
    int first = std::stoi(argv[1]), n = std::stoi(argv[2]);
    if (first < 153390000 || n <= 0 || first > 153496000 - n)
        return 2;
    std::ofstream out(argv[3], std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    for (int i = 0; i < n; i++)
        game(first + i, out);
    out.close();
}
