#include "../tiles/tokens.hpp"
#include "../actor/returns.hpp"
#include "practice.hpp"
#include <fstream>
using namespace mingju;
using namespace mingju::regional;
namespace {
struct Opportunity {
    Counts held, original;
    unsigned completed = 0;
    int needed, step = 0, draws = 0, type = 0, exact = 0, close = 0;
    Opportunity(const View &v, int discard) : held(v.hand), needed(4 - v.packs.size()) {
        --held.at(discard);
        original = held;
    }
    void event(int t, int time, int turn, bool own, bool claim) {
        // Verify any actually ready pung win can also be reached under the relaxed rule.
        int p = 0, a = 0;
        for (int k = 0; k < 27; k++) {
            int n = original[k] + (k == t);
            p += n == 3;
            a += n == 2;
        }
        if (p == needed && a == 1)
            exact = 1;
        if (step)
            return;
        if (own)
            held[t]++;
        unsigned trip = completed;
        if (!own && held[t] >= 2)
            trip |= 1u << t;
        if (claim)
            completed = trip;
        int pairs = 0;
        for (int k = 0; k < 27; k++) {
            pairs += held[k] >= 2;
            if (held[k] >= 3)
                trip |= 1u << k;
        }
        int count = __builtin_popcount(trip);
        // A release can finish the eye immediately but never builds a partial eye.
        bool eye = !own && held[t] == 1;
        if (count >= needed && pairs + eye >= needed + 1) {
            step = time;
            draws = turn;
            type = own ? 1 : 2;
        }
        if (count >= needed - 1 && pairs >= needed)
            close = 1;
        if (exact && !step)
            throw std::logic_error("missed immediate winning opportunity");
    }
};
void record(int seed, std::ofstream &out) {
    int seat = seed % 4;
    std::mt19937 gen(seed + 81821);
    int target = gen() % 10;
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
        for (auto &p : v.packs)
            if (p.type == 1)
                return;
        vector<Opportunity> options;
        for (auto &a : v.legal) {
            if (a.find("PLAY ") != 0)
                return;
            options.emplace_back(v, parse(a.substr(5)));
        }
        auto x = tiles::encode(v, plans::Supply(v));
        int k = actor::indexOf(v, r[seat]);
        g.advance(r);
        int step = 0, turn = 0;
        while (!g.done()) {
            if (++step > 350)
                throw std::logic_error("failed to finish");
            auto u = g.view(seat);
            auto action = sampled::opponents(g, seat);
            bool own = u.actor == seat && u.phase == "DRAW";
            bool offered = u.actor != seat && (u.phase == "PLAY" || u.phase == "ROB");
            if (offered)
                for (int s = (u.actor + 1) % 4; s != seat; s = (s + 1) % 4)
                    if (action[s] == "HU")
                        offered = false;
            bool claim = offered && u.phase == "PLAY" && u.left[0] > 0 &&
                         std::find(action.begin(), action.end(), "HU") == action.end();
            if (own || offered)
                for (auto &o : options)
                    o.event(u.tile, step, turn + own, own, claim);
            action[seat] = own ? "PLAY " + code(u.tile) : "PASS";
            g.advance(action);
            turn += own;
        }
        array<float, 12> meta{float(seed - 154160000), float(seat), float(v.left[0]),
                              float(v.packs.size()), float(v.phase == "DISCARD"), float(k),
                              float(v.legal.size()), float(step), float(turn)};
        out.write(reinterpret_cast<const char *>(&meta), sizeof(meta));
        out.write(reinterpret_cast<const char *>(&x), sizeof(x));
        array<array<float, 8>, 27> targetRows{};
        for (size_t i = 0; i < options.size(); i++) {
            int d = parse(v.legal[i].substr(5));
            auto &o = options[i];
            targetRows[d] = {1, float(i == size_t(k)), float(o.step), float(o.draws),
                             float(o.type == 1), float(o.type == 2), float(o.exact), float(o.close)};
        }
        out.write(reinterpret_cast<const char *>(&targetRows), sizeof(targetRows));
        return;
    }
}
} // namespace
int main(int argc, char **argv) {
    if (argc != 4)
        return 2;
    int first = std::stoi(argv[1]), n = std::stoi(argv[2]);
    if (n <= 0 || first < 154160000 || first > 154400000 - n)
        return 2;
    std::ofstream out(argv[3], std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    for (int i = 0; i < n; i++)
        record(first + i, out);
    out.close();
}
