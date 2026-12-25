#include "pay.hpp"
#include "choice.hpp"
#include <map>
namespace {
struct Rule {
    int model, group;
};
struct Row {
    int seed, model, group, changes;
    Pay y;
};
static_assert(sizeof(Row) == 20 * sizeof(int32_t));
using Ids = vector<int>;
void run(const vector<Rule> &rules, vector<Row> &rows, Ids ids, Game g, int seat, int from) {
    for (int k = from; k < 350; k++) {
        auto v = g.view(seat);
        auto start = Clock::now();
        auto r = sampled::opponents(g, seat);
        auto base = actor::historical(v, 5);
        std::map<int, std::pair<string, int>> advice;
        std::map<string, Ids> next;
        for (int i : ids) {
            auto [model, group] = rules[i];
            auto action = base;
            if (model && v.legal.size() > 1) {
                if (!advice.count(model)) {
                    auto alt = prefix_value::reference(v, model);
                    advice[model] = {alt, alt == base ? -1 : prefix_value::group(v, base, alt)};
                }
                if (group == advice.at(model).second) {
                    action = advice.at(model).first;
                    rows[i].changes++;
                }
            }
            next[action].push_back(i);
        }
        guard(start);
        if (next.size() == 1) {
            r[seat] = next.begin()->first;
            g.advance(r);
            if (!g.done())
                continue;
            auto y = end(g, v, seat, r[seat]);
            for (auto i : ids)
                rows[i].y = y;
        } else {
            for (auto &[op, sub] : next) {
                Game fork = g;
                r[seat] = op;
                fork.advance(r);
                if (!fork.done())
                    run(rules, rows, sub, fork, seat, k + 1);
                else {
                    auto y = end(fork, v, seat, op);
                    for (auto i : sub)
                        rows[i].y = y;
                }
            }
        }
        return;
    }
    throw std::logic_error("long game");
}
vector<Row> simulate(int seed, const vector<Rule> &rules) {
    Ids all;
    vector<Row> rows;
    for (auto &[m, k] : rules) {
        all.push_back(int(rows.size()));
        rows.push_back({seed, m, k, 0, {}});
    }
    run(rules, rows, all, Game(false, shuffleWall(108, seed)), seed % 4, 0);
    return rows;
}
} // namespace
int main(int argc, char **argv) {
    if (argc != 4)
        return 2;
    int first = std::stoi(argv[1]), n = std::stoi(argv[2]);
    if (n <= 0 || first < 159000000 || first > 159300000 - n)
        return 2;
    std::ifstream in(string(argv[0]) + ".txt");
    vector<Rule> rules{{0, -1}};
    int m, g;
    while (in >> m >> g) {
        if ((m != 14 && m != 794) || g < 0 || g > 12)
            return 2;
        rules.push_back({m, g});
    }
    if (!in.eof() || rules.size() < 2 || rules.size() > 5)
        return 2;
    std::ofstream out(argv[3], std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    for (int i = 0; i < n; i++) {
        int seed = first + i;
        auto rows = simulate(seed, rules);
        if (seed < 159001000)
            for (size_t j = 0; j < rows.size(); j++) {
                auto single = simulate(seed, {rules[j]}).front();
                if (single.y != rows[j].y || single.changes != rows[j].changes)
                    throw std::logic_error("shared prefix mismatch");
            }
        out.write((const char *)rows.data(), rows.size() * sizeof(Row));
    }
    out.close();
}
