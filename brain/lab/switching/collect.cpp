#include "switch.hpp"
#include "../cs_chance.hpp"
#include "practice.hpp"
#include <chrono>
#include <fstream>
using namespace mingju;
using namespace mingju::regional;
namespace {
using Clock = std::chrono::steady_clock;
struct End {
    sampled::Outcome result;
    sampled::Pair control;
    float net;
};
struct Row {
    switching::Input x;
    array<float, 12> info;
    array<End, 4> outcome;
};
static_assert(sizeof(Row) == 624 * sizeof(float));
void check(Clock::time_point start) {
    if (Clock::now() - start >= std::chrono::milliseconds(500))
        throw std::runtime_error("decision timeout");
}
End branch(regional::Table h, Replies first, int seat, bool policy) {
    End end{};
    h.advance(first);
    while (!h.done()) {
        sampled::observe(h, seat, end.control);
        auto start = Clock::now();
        auto reply = sampled::opponents(h, seat);
        reply[seat] = switching::policy(h.view(seat), policy);
        check(start);
        h.advance(reply);
    }
    end.result = sampled::utility(h, seat);
    end.net = h.scores()[seat];
    return end;
}
void record(int seed, std::ofstream &out) {
    int seat = seed % 4, step = 0;
    regional::Table g(false, shuffleWall(108, seed));
    while (!g.done()) {
        auto v = g.view(seat);
        auto t = Clock::now();
        auto r = sampled::opponents(g, seat);
        r[seat] = switching::policy(v, false);
        auto next = v.phase == "START" ? r[seat] : switching::policy(v, true);
        check(t);
        if (r[seat] == next) {
            g.advance(r);
            ++step;
            continue;
        }
        array<string, 2> moves{r[seat], next};
        Row row{};
        row.x = switching::encode(v, moves);
        row.info = {float(seed - 154740000),
                    float(seat),
                    float(step),
                    float(v.left[0]),
                    float(v.legal.size()),
                    float(actor::kind(moves[0])),
                    float(actor::kind(moves[1])),
                    float(v.fan.total),
                    float(v.packs.size()),
                    float(v.actor == seat),
                    float(v.phase == "DISCARD"),
                    float(v.phase == "PLAY")};
        for (int i = 0; i < 4; i++) {
            r[seat] = moves[i % 2];
            row.outcome[i] = branch(g, r, seat, i >= 2);
        }
        if (v.fan.total > 0) {
            for (int i = 0; i < 2; i++)
                if (moves[i] == "HU" && (row.outcome[i].net != row.outcome[i + 2].net ||
                                         row.outcome[i].result != row.outcome[i + 2].result))
                    throw std::logic_error("winning branch depends on continuation");
        }
        out.write(reinterpret_cast<const char *>(&row), sizeof(row));
        return;
    }
}
} // namespace
int main(int argc, char **argv) {
    if (argc != 4)
        return 2;
    int first = std::stoi(argv[1]), n = std::stoi(argv[2]);
    if (n <= 0 || first < 154740000 || first > 154858304 - n)
        return 2;
    std::ofstream out(argv[3], std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    for (int i = 0; i < n; i++)
        record(first + i, out);
    out.close();
}
