#pragma once
// Full legal-set policy. No shortlist, search rank or teacher move is passed to the actor.
#include "b15_changsha.hpp"
#include "b15_joint_score.hpp"
#include "b15_claim.hpp"
#include "b15_waits.hpp"
namespace mingju::regional::actor {
using Features = array<float, 224>;
using Hand = array<float, 96>;
enum Kind { Pass, Play, Chow, Pung, Replacement, Open, Win, Show };
inline int kind(const string &a) {
    if (a == "PASS")
        return Pass;
    if (a == "HU")
        return Win;
    if (a == "PENG")
        return Pung;
    if (a == "SHOW" || a == "TAKE")
        return Show;
    for (auto [prefix, k] :
         {std::pair{"PLAY ", Play}, {"CHI ", Chow}, {"BU ", Replacement}, {"OPEN ", Open}})
        if (a.find(prefix) == 0)
            return k;
    throw std::logic_error("unrecognized legal action");
}
struct Observation {
    const View &v;
    plans::Supply pool;
    array<array<float, 8>, 27> danger{};
    bool computed[27]{};
    explicit Observation(const View &source) : v(source), pool(v) {}
    Hand state(Counts h, const vector<Pack> &packs, int discard) {
        if (discard >= 0) {
            if (--h.at(discard) < 0)
                throw std::logic_error("actor discard");
            if (!computed[discard]) {
                danger[discard] = balance::jointPrediction(v, "PLAY " + code(discard));
                computed[discard] = true;
            }
        }
        if (std::accumulate(h.begin(), h.end(), 0) + 3 * int(packs.size()) != 13)
            throw std::logic_error("actor standing size");
        Hand x{};
        int j = 0;
        auto add = [&](float z) { x.at(j++) = z; };
        auto shape = handInput(v, h, packs);
        for (float q : shape)
            add(q);
        auto profile = pool.describe(v, h, packs);
        for (auto &scores : {changshaParent(shape), infer<8>(profile, balance::csB14After),
                             infer<8>(profile, balance::csB13After),
                             discard >= 0 ? danger[discard] : array<float, 8>{}})
            for (float q : scores)
                add(q);
        auto mask = waits::State(h, packs).masks();
        for (unsigned bits : {mask.win, mask.high}) {
            float copies = 0, draw = 0, give = 0, fast = 0, types = 0;
            for (; bits; bits &= bits - 1) {
                int t = __builtin_ctz(bits);
                copies += pool.n[t];
                draw += pool.draw[t];
                give += pool.give[t];
                fast += pool.fast[t];
                types += pool.n[t] > 0;
            }
            for (float z : {copies / 8, draw, give, fast, types / 4})
                add(z);
        }
        if (discard >= 0)
            for (float z : {pool.risk[discard], pool.draw[discard], pool.give[discard],
                            pool.fast[discard], float(h[discard] > 0), float(discard % 3 == 1)})
                add(z);
        else
            j += 6;
        if (j != 96)
            throw std::logic_error("actor state size");
        return x;
    }
    Hand after(const string &a, int k, int t) {
        auto h = v.hand;
        auto p = v.packs;
        if (k == Play)
            return state(h, p, t);
        if (k == Pung || k == Chow) {
            auto u = balance::width::postClaim(v, a);
            // Smooth summary of every permitted follow-up. The eventual discard is a new decision.
            Hand sum{};
            float total = 0;
            for (auto &op : u.legal) {
                auto x = state(u.hand, u.packs, parse(op.substr(5)));
                float val = x[56] + 5 * x[57] + 2 * x[58] + 10 * x[59] - 2 * x[72] - 5 * x[73];
                float w = std::exp(std::clamp(4 * val, -15.f, 15.f));
                total += w;
                for (int i = 0; i < 96; i++)
                    sum[i] += w * x[i];
            }
            if (total <= 0)
                throw std::logic_error("actor claim");
            for (float &q : sum)
                q /= total;
            return sum;
        }
        if (k == Open || k == Replacement) {
            int n = v.actor == v.seat ? (h[t] == 4 ? 4 : 1) : 3;
            if ((h[t] -= n) < 0)
                throw std::logic_error("actor replacement");
            if (n == 1) {
                auto it = std::find_if(p.begin(), p.end(),
                                       [&](auto &m) { return m.type == 2 && m.tile == t; });
                if (it == p.end())
                    throw std::logic_error("actor upgrade");
                it->type = 3;
            } else
                p.push_back({3, t, v.gold && n == 4 ? 0 : 1});
        }
        if (v.phase == "START" && v.gold && v.seat == v.dealer) {
            --h.at(v.tile);
        }
        if (k == Win && v.actor == v.seat && v.phase != "BLOOM")
            --h.at(v.tile);
        return state(h, p, -1);
    }
    vector<Features> choices(bool includeForcedDiscard = false) {
        const bool forced = includeForcedDiscard && v.phase == "DISCARD" &&
                            v.actor == v.seat && v.legal.size() == 1;
        if (v.lack[v.seat] >= 0 || (v.legal.size() < 2 && !forced))
            throw std::logic_error("not a Changsha choice");
        vector<Features> rows(v.legal.size());
        Hand mean{};
        for (size_t i = 0; i < v.legal.size(); i++) {
            auto &a = v.legal[i];
            int k = kind(a);
            int t = a.find(' ') == string::npos ? v.tile : parse(a.substr(a.find(' ') + 1));
            auto f = after(a, k, t);
            auto &x = rows[i];
            for (int j = 0; j < 96; j++) {
                mean[j] += f[j] / v.legal.size();
                x[j] = f[j];
            }
            int j = 192;
            auto add = [&](float z) { x.at(j++) = z; };
            for (int n = 0; n < 8; n++)
                add(n == k);
            for (float z :
                 {v.left[0] / 54.f, float(v.actor == v.seat), float(v.phase == "DISCARD"),
                  float(v.phase == "PLAY"), float(v.phase == "START"), float(v.phase == "ROB"),
                  float(v.seat == 0), float((v.seat + 4 - v.actor) % 4) / 3, v.packs.size() / 4.f,
                  float(v.fan.total > 0), float(v.fan.total >= 6), v.legal.size() / 15.f})
                add(z);
            if (t >= 0)
                for (float z :
                     {float(t % 3 == 1), float(t % 9 == 0 || t % 9 == 8), t / 26.f, float(t == v.tile),
                      v.hand[t] / 4.f, v.visible[t] / 4.f, pool.n[t] / 4.f, pool.draw[t], pool.give[t],
                      pool.fast[t], pool.chi[t], pool.risk[t]})
                    add(z);
            else
                j += 12;
            if (j != 224)
                throw std::logic_error("actor choice size");
        }
        for (auto &x : rows)
            for (int j = 0; j < 96; j++)
                x[96 + j] = x[j] - mean[j];
        return rows;
    }
};
} // namespace mingju::regional::actor
