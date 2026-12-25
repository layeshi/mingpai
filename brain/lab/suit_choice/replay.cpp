#include "../../src/b15_suit_choice.hpp"
#include "../cs_outcome.hpp"
#include "practice.hpp"
#include <chrono>
#include <fstream>
using namespace mingju;
using namespace mingju::regional;
namespace {
using Game = regional::Table;
using Clock = std::chrono::steady_clock;
using Scores = array<array<float, 9>, 12>;
void guard(Clock::time_point start) {
    if (Clock::now() - start >= std::chrono::milliseconds(500))
        throw std::runtime_error("replay decision timeout");
}
void play(Game g, int seat, vector<int> ids, Scores &scores, int depth) {
    while (!g.done()) {
        if (++depth > 350)
            throw std::logic_error("replay incomplete");
        auto t = Clock::now();
        auto v = g.view(seat);
        auto r = sampled::opponents(g, seat);
        auto parent = balanceAction(v, later::fixed).action;
        suit_choice::Choice q(v, parent);
        vector<int> keep, change;
        if (q.mode) {
            auto y = suit_choice::estimate(suit_choice::encode(v, parent, q));
            for (int k : ids) {
                bool take = k == 2;
                if (k >= 3) {
                    int mode = (k - 3) / 3, spec = (k - 3) % 3;
                    auto a = suit_choice::advantage(y[0], spec),
                         b = suit_choice::advantage(y[1], spec);
                    take = mode == 0 ? a > 0 : mode == 1 ? b > 0 : std::min(a, b) > 0;
                }
                (take ? change : keep).push_back(k);
            }
        } else
            keep = ids;
        guard(t);
        if (!change.empty() && !keep.empty()) {
            Game copy = g;
            r[seat] = q.alt;
            copy.advance(r);
            play(std::move(copy), seat, std::move(change), scores, depth);
            ids = std::move(keep);
            r[seat] = parent;
        } else
            r[seat] = keep.empty() ? q.alt : parent;
        g.advance(r);
    }
    auto y = sampled::utility(g, seat);
    for (int k : ids) {
        std::copy(y.begin(), y.end(), scores[k].begin());
        scores[k][8] = g.scores()[seat];
    }
}
void replay(int seed, std::ofstream &out) {
    int seat = seed % 4;
    Game g(false, shuffleWall(108, seed));
    while (!g.done()) {
        auto t = Clock::now();
        auto v = g.view(seat);
        auto r = sampled::opponents(g, seat);
        auto parent = r[seat] = balanceAction(v, later::fixed).action;
        suit_choice::Choice q(v, parent);
        if (!q.mode) {
            guard(t);
            g.advance(r);
            continue;
        }
        auto x = suit_choice::encode(v, parent, q);
        vector<Balance> arms;
        for (int m = 1; m <= 3; m++)
            for (int s = 0; s < 3; s++) {
                Balance w{6, m, s};
                w[23] = 808;
                arms.push_back(w);
            }
        auto answers = balanceMoves(v, arms);
        array<float, 12> meta{float(seed - 154480000), float(seat), float(q.mode)};
        vector<int> keep{0}, change{1, 2};
        for (int i = 0; i < 9; i++) {
            if (answers[i] != q.alt && answers[i] != parent)
                throw std::logic_error("unknown decision");
            bool chose = answers[i] == q.alt;
            meta[3 + i] = chose;
            (chose ? change : keep).push_back(i + 3);
        }
        guard(t);
        Scores scores{};
        auto h = g;
        g.advance(r);
        play(std::move(g), seat, std::move(keep), scores, 0);
        r[seat] = q.alt;
        h.advance(r);
        play(std::move(h), seat, std::move(change), scores, 0);
        out.write(reinterpret_cast<const char *>(&x), sizeof(x));
        out.write(reinterpret_cast<const char *>(&meta), sizeof(meta));
        out.write(reinterpret_cast<const char *>(&scores), sizeof(scores));
        return;
    }
}
} // namespace
int main(int argc, char **argv) {
    if (argc != 4)
        return 2;
    int first = std::stoi(argv[1]), n = std::stoi(argv[2]);
    if (first < 154614688 || n <= 0 || first > 154631072 - n)
        return 2;
    std::ofstream out(argv[3], std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    for (int i = 0; i < n; i++)
        replay(first + i, out);
    out.close();
}
