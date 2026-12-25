#include "../src/b15_safe.hpp"
#include "../src/b15_closing.hpp"
#include "practice.hpp"
#include "sc_chance.hpp"
#include <random>
#include <fstream>
using namespace mingju;
using namespace mingju::regional;
using namespace mingju::regional::balance;
// Frozen midpoint of the first Sichuan full-game training.
constexpr Balance teacher = teacherPolicy();
using Outcome = array<float, 8>;
Outcome settle(const regional::Table &g, int seat) {
    Outcome y{};
    y[0] = g.scores()[seat];
    for (auto &p : g.transfers()) {
        int delta = ((p.to == seat) - (p.from == seat)) * p.amount;
        if (p.reason == "CHECK")
            y[5] += delta;
        if (p.reason == "GANG")
            y[6] += delta;
        if (p.reason != "SELF" && p.reason != "HU" && p.reason != "ROB")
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
Replies others(const regional::Table &g, int seat) {
    Replies r;
    for (int s = 0; s < 4; s++)
        if (s != seat) {
            auto v = g.view(s);
            r[s] = choose(v, v.lack[s]).action;
        }
    return r;
}
Outcome alternate(regional::Table g, int seat, Replies r, const string &op,
                  const Balance &policy = teacher, chance::Adjustment *acc = nullptr) {
    r[seat] = op;
    g.advance(r);
    while (!g.done()) {
        if (acc)
            chance::observe(g, seat, *acc);
        r = others(g, seat);
        r[seat] = balanceAction(g.view(seat), policy).action;
        g.advance(r);
    }
    return settle(g, seat);
}
struct Trial {
    PolicyFeatures diff;
    Outcome alt;
};
void sample(int seed, std::ofstream &out) {
    int seat = seed % 4;
    std::mt19937 rng(seed + 8310);
    regional::Table g(true, shuffleWall(108, seed));
    vector<Trial> trials;
    while (!g.done()) {
        auto v = g.view(seat);
        auto r = others(g, seat);
        if (trials.size() < 4 && branch(v) && rng() % 100 < (v.actor == seat ? 25 : 65)) {
            vector<Proposal> items;
            r[seat] = proposals(v, teacher, items).action;
            if (seed < 117000000 && balanceAction(v, teacher).action != r[seat])
                throw std::logic_error("teacher mismatch");
            std::stable_sort(items.begin(), items.end(),
                             [](auto &a, auto &b) { return a.x[8] > b.x[8]; });
            // Rank each call by its best follow-up discard. If it wins priority,
            // the teacher chooses the actual discard from the new view.
            int style = rng() % 6, other = -1;
            float best = -1e9f;
            vector<string> seen{r[seat]};
            for (int i = 0; i < int(items.size()); i++) {
                if (std::find(seen.begin(), seen.end(), items[i].op) != seen.end())
                    continue;
                seen.push_back(items[i].op);
                auto &x = items[i].x;
                float u = x[8];
                if (style == 1)
                    u = x[0];
                if (style == 2)
                    u += 3 * x[2];
                if (style == 3)
                    u -= 3 * x[3] + x[4] + x[188];
                if (style == 4)
                    u += 2 * x[1];
                if (style == 5)
                    u += x[5] + x[6];
                if (u > best) {
                    best = u;
                    other = i;
                }
            }
            if (other >= 0 &&
                (v.actor != seat || items[0].x[8] - items[other].x[8] < 1.f || rng() % 4 == 0)) {
                auto x = items[0].x;
                for (size_t j = 0; j < x.size(); j++)
                    x[j] -= items[other].x[j];
                trials.push_back({x, alternate(g, seat, r, items[other].op)});
            }
        } else
            r[seat] = balanceAction(v, teacher).action;
        g.advance(r);
    }
    auto y = settle(g, seat);
    for (auto &trial : trials) {
        for (int i = 0; i < 8; i++)
            trial.alt[i] = y[i] - trial.alt[i];
        out.write((const char *)trial.diff.data(), sizeof(trial.diff));
        out.write((const char *)trial.alt.data(), sizeof(trial.alt));
    }
}

struct Pair {
    PolicyFeatures x, z;
    Outcome alternative;
    int net, cost, gang;
    chance::Adjustment chance{};
};
void refine(int seed, std::ofstream &out, bool control) {
    chance::Adjustment total{};
    int seat = seed % 4;
    auto base = continuation();
    std::mt19937 rng(seed + 9107);
    regional::Table g(true, shuffleWall(108, seed));
    vector<Pair> trials;
    while (!g.done()) {
        if (control)
            chance::observe(g, seat, total);
        auto v = g.view(seat);
        auto r = others(g, seat);
        if (trials.size() < 3 && branch(v) && rng() % 100 < (v.actor == seat ? 24 : 70)) {
            vector<Proposal> choices;
            r[seat] = continued(v, choices).action;
            if (seed < 121000000 && r[seat] != balanceAction(v, base).action)
                throw std::logic_error("continuation mismatch");
            std::stable_sort(choices.begin(), choices.end(),
                             [](auto &a, auto &b) { return a.x[9] > b.x[9]; });
            if (choices.front().op != r[seat])
                throw std::logic_error("score order changed");
            int mode = rng() % 9, index = -1;
            float best = -1.e9f;
            vector<string> used{r[seat]};
            for (int j = 1; j < int(choices.size()); j++) {
                if (std::find(used.begin(), used.end(), choices[j].op) != used.end())
                    continue;
                used.push_back(choices[j].op);
                auto &x = choices[j].x;
                float value = x[9];
                if (mode == 0)
                    value += 2 * x[2];
                if (mode == 1)
                    value += 1.2f * x[1];
                if (mode == 2)
                    value -= 2.5f * x[3] + x[188] + .3f * x[4];
                if (mode == 3)
                    value = x[0];
                if (mode == 4)
                    value += x[5] + .5f * x[6];
                if (value > best) {
                    best = value;
                    index = j;
                }
            }
            if (index >= 0 &&
                (v.actor != seat || choices[0].x[9] - choices[index].x[9] < .8f || rng() % 6 == 0)) {
                int gang = 0;
                for (auto &p : g.transfers())
                    if (p.reason == "GANG")
                        gang += ((p.to == seat) - (p.from == seat)) * p.amount;
                auto trace = total;
                trials.push_back(
                    {choices[0].x, choices[index].x,
                     alternate(g, seat, r, choices[index].op, base, control ? &trace : nullptr),
                     g.scores()[seat], v.previousLiability, gang, trace});
            }
        } else
            r[seat] = balanceAction(v, base).action;
        g.advance(r);
    }
    auto end = settle(g, seat);
    for (auto &p : trials) {
        auto y = end;
        for (auto q : {&y, &p.alternative}) {
            (*q)[0] -= p.net;
            (*q)[4] -= p.cost;
            (*q)[6] -= p.gang;
            if ((*q)[4] < 0)
                throw std::logic_error("negative future expenses");
        }
        for (auto f : {&p.x, &p.z})
            out.write((const char *)f->data(), sizeof(*f));
        for (auto z : {&y, &p.alternative})
            out.write((const char *)z->data(), sizeof(*z));
        if (control)
            for (int j = 0; j < 3; j++) {
                for (int k = 0; k < 8; k++)
                    p.chance[j][k] = total[j][k] - p.chance[j][k];
                out.write((const char *)p.chance[j].data(), sizeof(p.chance[j]));
            }
    }
}
struct SafetyTrial {
    PolicyFeatures x;
    Outcome alt;
    chance::Adjustment partial;
};
void safer(int seed, std::ofstream &out) {
    int seat = seed % 4;
    regional::Table g(true, shuffleWall(108, seed));
    vector<SafetyTrial> trials;
    chance::Adjustment total{};
    while (!g.done()) {
        chance::observe(g, seat, total);
        auto v = g.view(seat);
        auto r = others(g, seat);
        if (trials.size() < 4 && branch(v) && !v.previousLiability) {
            auto pair = protect(v);
            r[seat] = pair.first;
            if (seed < 128000000 && pair.first != balanceAction(v, aggressive()).action)
                throw std::logic_error("changed decision");
            if (!pair.second.empty()) {
                auto partial = total;
                auto y = alternate(g, seat, r, pair.second, aggressive(), &partial);
                trials.push_back({pair.difference, y, partial});
            }
        } else
            r[seat] = balanceAction(v, aggressive()).action;
        g.advance(r);
    }
    auto y = settle(g, seat);
    for (auto &p : trials) {
        for (int j = 0; j < 8; j++)
            p.alt[j] = y[j] - p.alt[j];
        out.write((const char *)p.x.data(), sizeof(p.x));
        out.write((const char *)p.alt.data(), sizeof(p.alt));
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 8; j++)
                p.partial[i][j] = total[i][j] - p.partial[i][j];
            out.write((const char *)p.partial[i].data(), sizeof(p.partial[i]));
        }
    }
}
void lastTurns(int seed, std::ofstream &out) {
    int seat = seed % 4;
    std::mt19937 rng(seed + 325);
    regional::Table g(true, shuffleWall(108, seed));
    vector<SafetyTrial> trials;
    chance::Adjustment total{};
    while (!g.done()) {
        auto v = g.view(seat);
        auto r = others(g, seat);
        if (v.left[0] <= 20)
            chance::observe(g, seat, total);
        if (trials.size() < 4 && closing(v)) {
            auto list = choicesAtEnd(v);
            r[seat] = list.front().op;
            if (seed < 131000000 && r[seat] != balanceAction(v, closingBase()).action)
                throw std::logic_error("wrong baseline");
            if (list.size() > 1 && (v.left[0] <= 8 || rng() % 100 < 68)) {
                int index = -1, kind = rng() % 6;
                float best = -1.e9f;
                for (int i = 1; i < int(list.size()); i++) {
                    auto &x = list[i].x;
                    float score = x[9];
                    if (kind == 0)
                        score += 1.6f * x[2] + .45f * x[6];
                    if (kind == 1)
                        score -= 3 * x[3] + x[19] + x[29];
                    if (kind == 2)
                        score += x[5] + x[27] + x[28];
                    if (kind == 3)
                        score = x[0];
                    if (score > best) {
                        index = i;
                        best = score;
                    }
                }
                auto diff = list.front().x;
                for (int j = 0; j < 256; j++)
                    diff[j] -= list[index].x[j];
                auto trace = total;
                auto y = alternate(g, seat, r, list[index].op, closingBase(), &trace);
                trials.push_back({diff, y, trace});
            }
        } else
            r[seat] = balanceAction(v, closingBase()).action;
        g.advance(r);
    }
    auto y = settle(g, seat);
    for (auto &p : trials) {
        for (int i = 0; i < 8; i++)
            p.alt[i] = y[i] - p.alt[i];
        out.write((const char *)p.x.data(), sizeof(p.x));
        out.write((const char *)p.alt.data(), sizeof(p.alt));
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 8; j++)
                p.partial[i][j] = total[i][j] - p.partial[i][j];
            out.write((const char *)p.partial[i].data(), sizeof(p.partial[i]));
        }
    }
}
int main(int argc, char **argv) {
    if (argc == 5 && string(argv[1]) == "closing") {
        int first = std::stoi(argv[2]), n = std::stoi(argv[3]);
        if (first < 130900000 || n < 1 || first > 132000000 - n)
            return 2;
        std::ofstream out(argv[4], std::ios::binary);
        out.exceptions(std::ios::failbit | std::ios::badbit);
        for (int i = 0; i < n; i++)
            lastTurns(first + i, out);
        out.close();
        return 0;
    }
    if (argc == 5 && string(argv[1]) == "safety") {
        int first = std::stoi(argv[2]), n = std::stoi(argv[3]);
        if (first < 127900000 || n < 1 || first > 129000000 - n)
            return 2;
        std::ofstream out(argv[4], std::ios::binary);
        out.exceptions(std::ios::failbit | std::ios::badbit);
        for (int i = first; i < first + n; i++)
            safer(i, out);
        out.close();
        return 0;
    }
    bool control = argc == 5 && string(argv[1]) == "chance";
    bool second = control || (argc == 5 && string(argv[1]) == "refine");
    if (second) {
        ++argv;
        --argc;
    }

    if (argc != 4)
        return 2;
    int first = std::stoi(argv[1]), n = std::stoi(argv[2]);
    if (first < (second ? 120900000 : 116900000) || n < 1 ||
        first > (second ? 126000000 : 118000000) - n)
        return 2;
    std::ofstream out(argv[3], std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    for (int i = first; i < first + n; i++)
        if (second)
            refine(i, out, control);
        else
            sample(i, out);
    out.close();
}
