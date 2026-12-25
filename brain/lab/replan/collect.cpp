#include "choice.hpp"
#include "../cs_chance.hpp"
#include "practice.hpp"
#include <fstream>
#include <chrono>
using namespace mingju;
using namespace mingju::regional;
namespace {
using Game = regional::Table;
using Clock = std::chrono::steady_clock;
void guard(Clock::time_point start) {
    if (Clock::now() - start >= std::chrono::milliseconds(500))
        throw std::runtime_error("decision timeout");
}
struct Result {
    sampled::Outcome y{};
    sampled::Pair control{};
    float net = 0, cost = 0, income = 0, selfPaid = 0, show = 0, steps = 0;
};
struct Row {
    array<targets::Row, 2> x{};
    array<float, 12> meta{};
    array<Result, 6> z{};
};
static_assert(sizeof(Row) == 704 * sizeof(float));
Result finish(Game g, int seat, Replies r, int mode) {
    Result z{};
    int left = mode > 0 ? 2 : 0;
    for (int k = 0; k < 350; k++) {
        if (k) {
            sampled::observe(g, seat, z.control);
            auto start = Clock::now();
            auto v = g.view(seat);
            r = sampled::opponents(g, seat);
            if (mode < 0)
                r[seat] = actor::historical(v, 5);
            else {
                if (!v.packs.empty() || v.left[0] < 16)
                    left = 0;
                bool use = left > 0 && paths::eligible(v);
                auto &policy = mode == 1 ? paths::preserve : paths::speed;
                r[seat] = balanceAction(v, use ? policy : commit::parent).action;
                if (v.actor == seat && r[seat].find("PLAY ") == 0 && left > 0)
                    --left;
                z.steps += use;
            }
            guard(start);
        }
        g.advance(r);
        if (!g.done())
            continue;
        z.y = sampled::utility(g, seat);
        z.net = g.scores()[seat];
        for (auto &p : g.transfers()) {
            if (p.reason == "SHOW")
                z.show += p.amount * ((p.to == seat) - (p.from == seat));
            else if (p.to == seat)
                z.income += p.amount;
            else if (p.from == seat) {
                if (p.reason == "SELF")
                    z.selfPaid += p.amount;
                else
                    z.cost += p.amount;
            }
        }
        if (z.net != z.income + z.show - z.cost - z.selfPaid)
            throw std::logic_error("payment");
        return z;
    }
    throw std::logic_error("long game");
}
void record(int seed, std::ofstream &out) {
    int seat = seed % 4;
    Game g(false, shuffleWall(108, seed));
    while (!g.done()) {
        auto start = Clock::now();
        auto v = g.view(seat);
        auto r = sampled::opponents(g, seat);
        auto base = r[seat] = actor::historical(v, 5);
        if (!paths::eligible(v)) {
            guard(start);
            g.advance(r);
            continue;
        }
        replan::Choice a(v);
        if (a.op(a.best) != base)
            throw std::logic_error("decision mismatch");
        if (!a.q.options[0].valid && !a.q.options[1].valid) {
            guard(start);
            g.advance(r);
            continue;
        }
        Row b{};
        for (int i = 0; i < 2; i++)
            if (a.q.options[i].valid)
                b.x[i] = a.q.options[i].x;
        b.meta = {float(seed - 159300000),
                  float(seat),
                  float(v.left[0]),
                  float(v.actor == seat),
                  float(actor::indexOf(v, a.op(0))),
                  float(actor::indexOf(v, a.op(1))),
                  float(actor::indexOf(v, a.op(2))),
                  float(a.best),
                  a.score[0],
                  a.score[1],
                  float(actor::kind(a.op(0))),
                  float(v.legal.size())};
        guard(start);
        for (int i = 0; i < 3; i++) {
            r[seat] = a.op(i);
            if (i && a.op(i) == a.op(0)) {
                b.z[i] = b.z[0];
                b.z[3 + i] = b.z[3];
                continue;
            }
            b.z[i] = i == 2 && a.op(1) == a.op(2) ? b.z[1] : finish(g, seat, r, -1);
            if (seed < 159320000)
                b.z[3 + i] = finish(g, seat, r, i);
        }
        if (seed < 159301000) {
            Game replay(false, shuffleWall(108, seed));
            auto replies = sampled::opponents(replay, seat);
            replies[seat] = actor::historical(replay.view(seat), 5);
            auto ref = finish(replay, seat, replies, -1);
            auto &actual = b.z[a.best];
            if (ref.y != actual.y || ref.net != actual.net || ref.cost != actual.cost ||
                ref.selfPaid != actual.selfPaid || ref.income != actual.income)
                throw std::logic_error("replay mismatch");
        }
        out.write((const char *)&b, sizeof(b));
        return;
    }
}
} // namespace
int main(int argc, char **argv) {
    if (argc != 4)
        return 2;
    int first = std::stoi(argv[1]), n = std::stoi(argv[2]);
    if (n <= 0 || first < 159300000 || first > 159800000 - n)
        return 2;
    std::ofstream out(argv[3], std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    for (int i = 0; i < n; i++)
        record(first + i, out);
    out.close();
}
