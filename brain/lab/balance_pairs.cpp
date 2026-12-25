#include "../src/b15_pairs.hpp"
#include "practice.hpp"
#include "../src/b15_strategy.hpp"
#include <fstream>
#include <random>
using namespace mingju;
using namespace mingju::regional;
using namespace mingju::regional::balance;
using Outcome = array<float, 8>;
Replies moves(const regional::Table &g, int seat) {
    Replies a;
    for (int s = 0; s < 4; s++) {
        auto v = g.view(s);
        a[s] = s == seat ? b14(v).action : choose(v, v.lack[s]).action;
    }
    return a;
}
Outcome settle(regional::Table g, int seat, Replies a, const Action &op) {
    a[seat] = op.op;
    g.advance(a);
    bool claim = op.op == "PENG";
    while (!g.done()) {
        auto v = g.view(seat);
        a = moves(g, seat);
        if (claim && v.phase == "DISCARD" && v.actor == seat)
            a[seat] = "PLAY " + code(op.t);
        g.advance(a);
        claim = false;
    }
    Outcome y{};
    y[0] = g.scores()[seat];
    for (auto &p : g.transfers()) {
        int delta = ((p.to == seat) - (p.from == seat)) * p.amount;
        if (p.reason == "CHECK")
            y[5] += delta;
        if (p.reason == "GANG")
            y[6] += delta;
        if (p.reason != "HU" && p.reason != "SELF" && p.reason != "ROB")
            continue;
        if (p.to == seat) {
            y[1] = 1;
            y[2] = p.amount >= 2;
            y[7] = p.reason == "SELF";
        }
        if (p.from == seat && p.reason != "SELF") {
            y[3] = 1;
            y[4] += p.amount;
        }
    }
    return y;
}
void sample(int seed, std::ofstream &out, bool raw) {
    std::mt19937 rng(seed + 6530);
    int seat = seed % 4;
    regional::Table g(true, shuffleWall(108, seed));
    while (!g.done()) {
        auto v = g.view(seat);
        Replies a = moves(g, seat);
        if (branch(v) && (v.actor != seat || rng() % 3 == 0)) {
            Board board(v);
            auto &c = board.actions;
            if (c.size() >= 2) {
                int k = 1 + rng() % std::min<int>(c.size() - 1, 4);
                if (v.actor != seat)
                    for (int i = 1; i < (int)c.size(); i++)
                        if (c[i].op != c[0].op) {
                            k = i;
                            break;
                        }
                if (raw && v.actor == seat && rng() % 3 == 0) {
                    float best = -1e9f;
                    for (int j = 1; j < (int)c.size(); j++) {
                        auto d = board.odds[c[j].t];
                        float val = c[j].score - 5 * (d.risk + d.big + 2 * d.pure);
                        if (val > best) {
                            best = val;
                            k = j;
                        }
                    }
                }
                if (raw || c[0].score - c[k].score < .8f || v.actor != seat || rng() % 4 == 0) {
                    auto x = board.features(c[0]), z = board.features(c[k]);
                    auto y = settle(g, seat, a, c[0]), q = settle(g, seat, a, c[k]);
                    if (raw) {
                        out.write((const char *)x.data(), 178 * sizeof(float));
                        out.write((const char *)z.data(), 178 * sizeof(float));
                        out.write((const char *)y.data(), sizeof(y));
                        out.write((const char *)q.data(), sizeof(q));
                    } else {
                        for (size_t i = 0; i < x.size(); i++)
                            x[i] -= z[i];
                        for (int i = 0; i < 8; i++)
                            y[i] -= q[i];
                        out.write((const char *)x.data(), sizeof(x));
                        out.write((const char *)y.data(), sizeof(y));
                    }
                }
            }
        }
        g.advance(a);
    }
}
void targeted(int seed, std::ofstream &out) {
    std::mt19937 rng(seed + 81917);
    int seat = seed % 4;
    regional::Table g(true, shuffleWall(108, seed));
    while (!g.done()) {
        auto v = g.view(seat);
        auto a = moves(g, seat);
        if (branch(v) && (v.actor != seat || rng() % 3 != 0)) {
            Board board(v);
            auto &c = board.actions;
            vector<std::pair<int, adapt::Evaluation>> all;
            int top = -1;
            for (int j = 0; j < int(c.size()); j++) {
                if (j >= 6 && c[j].op != "HU" && c[j].op != "PASS")
                    continue;
                all.emplace_back(j, adapt::evaluate(board, c[j]));
                if (top < 0 || all.back().second.base > all[top].second.base)
                    top = all.size() - 1;
            }
            if (all.size() >= 2) {
                int mode = rng() % 5;
                int next = -1;
                float best = -1e6f;
                for (int j = 0; j < int(all.size()); j++)
                    if (j != top) {
                        auto &[i, e] = all[j];
                        auto d = c[i].t < 0 ? Odds{} : board.odds[c[i].t];
                        float u = e.base;
                        if (mode == 0)
                            u += 3.3f * e.mean[3];
                        if (mode == 1)
                            u -= 3 * e.mean[3] + 1.5f * d.risk;
                        if (mode == 2)
                            u += 2 * e.mean[2];
                        if (mode == 3)
                            u += 1.5f * e.mean[1];
                        if (mode == 4)
                            u -= 4 * d.risk;
                        if (u > best) {
                            best = u;
                            next = j;
                        }
                    }
                auto &[i, l] = all[top];
                auto &[j, r] = all[next];
                a[seat] = c[i].op;
                if (l.base - r.base < .8f || v.actor != seat || rng() % 5 == 0) {
                    auto x = adapt::profile(board, c[i], l), z = adapt::profile(board, c[j], r);
                    auto y = settle(g, seat, a, c[i]), q = settle(g, seat, a, c[j]);
                    out.write((const char *)x.data(), sizeof(x));
                    out.write((const char *)z.data(), sizeof(z));
                    out.write((const char *)y.data(), sizeof(y));
                    out.write((const char *)q.data(), sizeof(q));
                }
            }
        }
        g.advance(a);
    }
}
int main(int argc, char **argv) {
    bool focus = argc == 5 && string(argv[1]) == "focus";
    bool raw = argc == 5 && string(argv[1]) == "raw";
    if (raw || focus)
        ++argv;
    else if (argc != 4)
        return 2;
    std::ofstream out(argv[3], std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    int first = std::stoi(argv[1]), n = std::stoi(argv[2]);
    for (int i = first; i < first + n; i++)
        if (focus)
            targeted(i, out);
        else
            sample(i, out, raw);
    out.close();
}
