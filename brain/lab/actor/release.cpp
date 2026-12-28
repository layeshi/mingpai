// Simulation-only control variates. Never included by the action-selection library.
#include "returns.hpp"
#include "../../src/b15_transition.hpp"
#include "../cs_chance.hpp"
#include "practice.hpp"
#include <fstream>
using namespace mingju;
using namespace mingju::regional;
namespace {
using sampled::Outcome;
using Corrections = array<Outcome, 4>;
struct Sample {
    actor::Features x[2];
    array<float, 16> meta{};
    Outcome result[2]{};
    Corrections correction{};
};
// The fixed base strategy always accepts a win, then prefers replacement over any discard.
int discard(View &u, int t, bool win) {
    if (win)
        return -1;
    ++u.hand[t];
    if (u.left[0] > 0) {
        for (int i = 0; i < 27; i++)
            if (u.hand[i] == 4) {
                --u.hand[t];
                return -1;
            }
        for (auto &p : u.packs)
            if (p.type == 2 && u.hand[p.tile]) {
                --u.hand[t];
                return -1;
            }
    }
    u.tile = t;
    u.legal.clear();
    for (int i = 0; i < 27; i++)
        if (u.hand[i])
            u.legal.push_back("PLAY " + code(i));
    int ans = parse(choose(u, -1).action.substr(5));
    --u.hand[t];
    return ans;
}
void observe(const regional::Table &g, const Seats &policies, int seat, const Replies &actual,
             Corrections &c, int &checked) {
    auto v = g.view(seat);
    if (v.phase != "DRAW" || (v.gold && (!v.river.size || !v.left[0] || v.lockedSeats[v.actor])))
        return;
    sampled::Pair p{};
    sampled::observe(g, seat, p);
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 8; j++)
            c[i][j] += p[i][j];
    int s = v.actor;
    if (s != seat && policies[s] != 0)
        return;
    auto mine = waits::State(v.hand, v.packs).masks();
    if (s != seat && !mine.win)
        return;
    array<View, 4> view;
    for (int i = 0; i < 4; i++)
        view[i] = g.view(i);
    int taken = view[s].tile;
    --view[s].hand.at(taken);
    array<waits::Mask, 4> mask{};
    for (int i = 0; i < 4; i++)
        mask[i] = waits::State(view[i].hand, view[i].packs).masks();
    array<int, 27> stock{};
    for (int t = 0; t < 27; t++) {
        stock[t] = 4 - v.visible[t];
        for (int i = 0; i < 4; i++)
            stock[t] -= view[i].hand[t] - (i == seat ? 0 : g.revealed(i)[t]);
    }
    int n = v.left[0] + (v.gold ? 1 : 3);
    if (std::accumulate(stock.begin(), stock.end(), 0) != n || stock[taken] < 1)
        throw std::logic_error("unknown draw distribution");
    for (int t = 0; t < 27; t++)
        if (stock[t]) {
            float w = float(stock[t]) / n - float(t == taken);
            bool won = mask[s].win & (1u << t);
            if (s != seat) {
                int d = discard(view[s], t, won);
                if (t == taken) {
                    if ((d >= 0 && actual[s] != "PLAY " + code(d)) ||
                        (d < 0 && actual[s] != "HU" && actual[s].find("BU ") != 0))
                        throw std::logic_error("different base move");
                    checked++;
                }
                if (d < 0 || !(mine.win & (1u << d)))
                    continue;
                auto hand = v.hand;
                ++hand[d];
                int amount = handScore(hand, v.packs, -1);
                if (amount > v.passedValue[seat])
                    sampled::adjust(c[2], s, seat, amount, seat, w, v.dealer);
            } else if (!won) {
                auto hand = view[s].hand;
                ++hand[t];
                waits::State candidate(hand, v.packs);
                array<int, 4> best{};
                for (int d = 0; d < 27; d++)
                    if (hand[d]) {
                        candidate.change(d, -1);
                        auto m = candidate.masks();
                        candidate.change(d, 1);
                        for (int h = 0; h < 2; h++) {
                            unsigned bits = h ? m.high : m.win;
                            int copies = 0, kinds = 0;
                            while (bits) {
                                int a = __builtin_ctz(bits);
                                bits &= bits - 1;
                                int live = stock[a] - (t == a);
                                copies += live;
                                kinds += live > 0;
                            }
                            best[h] = std::max(best[h], copies);
                            best[h + 2] = std::max(best[h + 2], kinds);
                        }
                    }
                for (int j = 0; j < 4; j++) {
                    c[3][j] += w * best[j];
                    c[3][j + 4] += w * (best[j] > 0);
                }
            }
        }
}
size_t alternative(const vector<actor::Features> &rows, size_t original, std::mt19937 &rng) {
    vector<double> w(rows.size(), -1e30);
    Balance value{6, 1, 80, 500, 400, 40, 0, 200};
    bool random = rng() % 10 == 0;
    for (size_t i = 0; i < rows.size(); i++)
        if (i != original) {
            float prior = actor::forward(rows[i], 785)[0];
            float q = transition::score(transition::estimate(rows[i], 794), value, 0, false);
            w[i] = random ? 0 : .45 * prior + 2.5 * q;
        }
    double best = *std::max_element(w.begin(), w.end());
    for (auto &a : w)
        a = std::exp(a - best);
    auto index = std::discrete_distribution<int>(w.begin(), w.end())(rng);
    if (size_t(index) == original)
        throw std::logic_error("duplicate");
    return index;
}
Outcome follow(regional::Table g, const Seats &policies, int seat, Replies r, Corrections &corr,
               int &checked, float &paidBig) {
    g.advance(r);
    while (!g.done()) {
        r = actor::responses(g, policies);
        observe(g, policies, seat, r, corr, checked);
        g.advance(r);
    }
    auto events = actor::classify(g, seat);
    paidBig = events[5] + events[7];
    return sampled::utility(g, seat);
}
void record(int seed, std::ofstream &out, int &checked) {
    int seat = seed % 4;
    regional::Table g(false, shuffleWall(108, seed));
    std::mt19937 rng(seed + 31657);
    auto policies = actor::lineup(seed);
    Corrections sum{};
    vector<Sample> records;
    while (!g.done()) {
        auto v = g.view(seat);
        auto r = actor::responses(g, policies);
        observe(g, policies, seat, r, sum, checked);
        if (records.size() < 2 && v.legal.size() > 1 && v.phase != "START" && v.fan.total <= 0 &&
            rng() % 100 < 17) {
            auto x = actor::Observation(v).choices();
            size_t i = actor::indexOf(v, r[seat]), j = alternative(x, i, rng);
            Sample a{};
            a.x[0] = x[i];
            a.x[1] = x[j];
            a.meta = {float(seed - 153200000),
                      float(seat),
                      float(records.size()),
                      float(i),
                      float(j),
                      float(x.size()),
                      float(actor::kind(v.legal[i])),
                      float(actor::kind(v.legal[j])),
                      float(v.left[0])};
            auto b = r;
            b[seat] = v.legal[j];
            a.correction = sum;
            a.result[1] = follow(g, policies, seat, b, a.correction, checked, a.meta[10]);
            records.push_back(a);
        }
        g.advance(r);
    }
    auto y = sampled::utility(g, seat);
    auto events = actor::classify(g, seat);
    for (auto &a : records) {
        // cs-v2: a payment of 6 can also be three small wins. Store actual types.
        a.meta[9] = events[5] + events[7];
        a.meta[11] = 2;
        a.result[0] = y;
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 8; j++)
                a.correction[i][j] -= sum[i][j];
        static_assert(sizeof(Sample) == 512 * sizeof(float));
        out.write((char *)&a, sizeof(a));
    }
}
} // namespace
int main(int argc, char **argv) {
    if (argc != 4)
        return 2;
    int first = std::stoi(argv[1]), n = std::stoi(argv[2]), checked = 0;
    if (first < 153190000 || n <= 0 || first > 153264000 - n)
        return 2;
    std::ofstream out(argv[3], std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    for (int i = 0; i < n; i++)
        record(first + i, out, checked);
    out.close();
    std::ofstream trace(string(argv[3]) + ".checked");
    trace << checked << "\n";
    return !trace.good();
}
