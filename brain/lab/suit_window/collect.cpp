// A relaxed availability label, never an action rule or settlement.
#include "../actor/returns.hpp"
#include "../tiles/tokens.hpp"
#include "practice.hpp"
#include <fstream>
using namespace mingju;
using namespace mingju::regional;
namespace {
using fit::power;
constexpr int radix = 1953125;
int copies(int key, int rank) { return key / power[rank] % 5; }
bool complete(int key, int need) {
    if (fit::shapes(key).fit[need][fit::Any].held == 3 * need + 2)
        return true;
    if (need != 4)
        return false;
    int n = 0;
    for (int i = 0; i < 9; i++)
        n += copies(key, i) / 2;
    return n >= 7;
}
struct Event {
    int rank, step, turns;
    bool own, chow, call;
};
struct Result {
    int type = 0, step = 0, turns = 0, exposed = 0;
};
Result run(int key, int need, const vector<Event> &events) {
    vector<int> states{key + need * radix}, next;
    for (auto &e : events) {
        next.clear();
        int t = e.rank;
        for (int entry : states) {
            int q = entry % radix, k = entry / radix;
            if (copies(q, t) == 4)
                throw std::logic_error("fifth copy");
            int arrived = q + power[t];
            if (complete(arrived, k))
                return {e.own ? 1 : 2, e.step, e.turns, need - k};
            if (e.own) {
                next.push_back(arrived + k * radix);
                continue;
            }
            next.push_back(entry);
            if (!e.call || k == 0)
                continue;
            if (copies(q, t) >= 2)
                next.push_back(q - 2 * power[t] + (k - 1) * radix);
            if (e.chow)
                for (int i = std::max(0, t - 2); i <= std::min(6, t); ++i) {
                    int x = arrived;
                    bool ok = true;
                    for (int j = i; j < i + 3; j++) {
                        if (!copies(x, j)) {
                            ok = false;
                            break;
                        }
                        x -= power[j];
                    }
                    if (ok)
                        next.push_back(x + (k - 1) * radix);
                }
        }
        std::sort(next.begin(), next.end());
        next.erase(std::unique(next.begin(), next.end()), next.end());
        states.swap(next);
    }
    return {};
}
void verify(const View &v, int suit, int discard, int key, int need) {
    auto h = v.hand;
    --h[discard];
    for (int t = 0; t < 9; t++) {
        int i = t + 9 * suit;
        if (v.hand[i] + v.visible[i] >= 4)
            continue;
        ++h[i];
        bool pure = true;
        for (int j = 0; j < 27; j++)
            if (j / 9 != suit && h[j])
                pure = false;
        if (complete(key + power[t], need) != (pure && points(h, v.packs, -1) == 6))
            throw std::logic_error("mismatched immediate flush");
        --h[i];
    }
}
void game(int seed, std::ofstream &out) {
    int seat = seed % 4;
    std::mt19937 rng(seed + 14771);
    int target = rng() % 10;
    regional::Table g(false, shuffleWall(108, seed));
    while (!g.done()) {
        auto v = g.view(seat);
        auto r = sampled::opponents(g, seat);
        r[seat] = actor::historical(v, 5);
        if (r[seat].find("PLAY ") != 0 || target-- != 0) {
            g.advance(r);
            continue;
        }
        if (v.legal.size() < 2 || v.left[0] <= 0)
            return;
        for (auto &a : v.legal)
            if (a.find("PLAY ") != 0)
                return;
        int suit = -1, n[3]{};
        for (auto &p : v.packs) {
            if (suit != -1 && p.tile / 9 != suit)
                return;
            suit = p.tile / 9;
            n[suit] += 3;
        }
        for (int i = 0; i < 27; i++)
            n[i / 9] += v.hand[i];
        if (suit < 0)
            suit = std::max_element(n, n + 3) - n;
        int need = 4 - v.packs.size();
        if (n[suit] < 6 || n[suit] == 14 || n[suit] == 3 * int(v.packs.size()))
            return;
        int key = 0, other = -1;
        for (int i = 0; i < 27; i++)
            if (i / 9 == suit)
                key += v.hand[i] * power[i % 9];
            else if (v.hand[i])
                other = i;
        if (other < 0)
            throw std::logic_error("no outside option");
        int d = parse(r[seat].substr(5));
        auto board = tiles::encode(v, plans::Supply(v));
        vector<Event> sequence;
        g.advance(r);
        int step = 0, turn = 0;
        while (!g.done()) {
            if (++step > 350)
                throw std::logic_error("end");
            auto u = g.view(seat);
            auto action = sampled::opponents(g, seat);
            bool own = u.actor == seat && u.phase == "DRAW";
            bool offer = u.actor != seat && (u.phase == "PLAY" || u.phase == "ROB");
            if (offer)
                for (int s = (u.actor + 1) % 4; s != seat; s = (s + 1) % 4)
                    if (action[s] == "HU")
                        offer = false;
            bool call = offer && u.phase == "PLAY" && u.left[0] > 0 &&
                        std::find(action.begin(), action.end(), "HU") == action.end();
            if (call && (u.actor + 1) % 4 == seat)
                for (int s = 0; s < 4; s++)
                    if (action[s] == "PENG" || action[s].find("BU ") == 0)
                        call = false;
            turn += own;
            if ((offer || own) && u.tile / 9 == suit)
                sequence.push_back({u.tile % 9, step, turn, own, (u.actor + 1) % 4 == seat, call});
            action[seat] = own ? "PLAY " + code(u.tile) : "PASS";
            g.advance(action);
        }
        array<float, 12> meta{float(seed - 154320000),
                              float(seat),
                              float(suit),
                              float(n[suit]),
                              float(v.left[0]),
                              float(need),
                              float(v.phase == "DISCARD"),
                              float(d / 9 == suit ? d % 9 : 9),
                              float(step),
                              float(turn),
                              float(sequence.size())};
        array<array<float, 6>, 10> y{};
        for (int i = 9; i >= 0; i--) {
            if (i < 9 && copies(key, i) == 0)
                continue;
            int rest = key - (i == 9 ? 0 : power[i]);
            verify(v, suit, i == 9 ? other : suit * 9 + i, rest, need);
            auto z = run(rest, need, sequence);
            y[i] = {1,
                    float(z.type == 1),
                    float(z.type == 2),
                    float(z.step),
                    float(z.turns),
                    float(z.exposed)};
            if (z.type && (!y[9][3] || y[9][3] > z.step))
                throw std::logic_error(
                    "retaining an extra copy cannot delay the first opportunity");
        }
        out.write(reinterpret_cast<const char *>(&meta), sizeof(meta));
        out.write(reinterpret_cast<const char *>(&board), sizeof(board));
        out.write(reinterpret_cast<const char *>(&y), sizeof(y));
        return;
    }
}
} // namespace
int main(int argc, char **argv) {
    if (argc != 4)
        return 2;
    int first = std::stoi(argv[1]), n = std::stoi(argv[2]);
    if (n <= 0 || first < 154320000 || first > 154600000 - n)
        return 2;
    std::ofstream out(argv[3], std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    for (int i = 0; i < n; i++)
        game(first + i, out);
    out.close();
}
