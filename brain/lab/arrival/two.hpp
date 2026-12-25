#pragma once
#include "../../src/b15_arrival.hpp"
#include "../../src/b15_transition.hpp"
#include "../../src/b15_targets.hpp"
namespace mingju::regional::arrival::two {
struct Value {
    float gain = 0, win = 0, big = 0, self = 0, highSelf = 0, risk = 0;
    float utility() const { return gain + win + 3 * big - 4 * risk; }
    void add(const Value &v, float a) {
        gain += v.gain * a;
        win += v.win * a;
        big += v.big * a;
        self += v.self * a;
        highSelf += v.highSelf * a;
        risk += v.risk * a;
    }
};
using Stages = array<Value, 3>;
struct Branch {
    float rate;
    Value payoff;
};
struct Search {
    const Inputs &input;
    const plans::Supply &pool;
    Counts hand;
    waits::State state;
    array<array<float, 8>, 27> danger{};
    float own[27][3]{}, give[27][3]{};
    unsigned live = 0;
    bool verify;
    Search(const Inputs &in, int d, bool check)
        : input(in), pool(in.state.pool), hand(in.v.hand), state(hand, in.v.packs), verify(check) {
        --hand.at(d);
        state.change(d, -1);
        for (int i = 0; i < 27; i++)
            if (in.v.hand[i])
                danger[i] = balance::jointPrediction(in.v, "PLAY " + code(i));
        for (int t = 0; t < 27; t++)
            if (pool.n[t]) {
                live |= 1u << t;
                auto p = predict(input.encode(t, d, danger.at(d)));
                float left = 1;
                for (int k = 0; k < 3; k++) {
                    float q = p[2 * k] + p[2 * k + 1];
                    float factor = -std::log1p(-std::min(.99999f, q / std::max(1.e-6f, left))) /
                                   std::max(q, 1.e-9f);
                    own[t][k] = p[2 * k] * factor;
                    give[t][k] = p[2 * k + 1] * factor;
                    left -= q;
                }
            }
    }
    // Values of a live wait beginning halfway through each window.
    Stages wait(waits::Mask m, int used, int d) const {
        float rate[3]{};
        Stages prize{};
        for (unsigned bits = m.win & live; bits; bits &= bits - 1) {
            int t = __builtin_ctz(bits);
            float f = t == used ? 1.f - 1.f / pool.n[t] : 1.f;
            bool big = m.high & (1u << t);
            for (int k = 0; k < 3; k++) {
                float self = f * own[t][k], ron = f * give[t][k], both = self + ron;
                rate[k] += both;
                prize[k].add(
                    {(3 * self + ron) * (big ? 6 : 1), both, big ? both : 0, self, big ? self : 0, 0},
                    1);
            }
        }
        Value next{};
        Stages after{};
        for (int k = 2; k >= 0; k--) {
            auto interval = [&](float fraction) {
                Value a = next;
                float w = -std::expm1(-fraction * rate[k]);
                a.add(next, -w);
                if (rate[k] > 0)
                    a.add(prize[k], w / rate[k]);
                return a;
            };
            auto mid = interval(.5f);
            auto &r = danger[d];
            mid.add(mid, -r[0]);
            mid.gain -= r[0] + 5 * r[1];
            mid.risk = r[0];
            after[k] = mid;
            next = interval(1);
        }
        return after;
    }
    Stages select(waits::State s, Counts h, int incoming, const vector<Pack> &packs) const {
        Stages best{};
        for (int d = 0; d < 27; d++)
            if (h[d]) {
                if (d == incoming && s.packs == state.packs)
                    continue;
                s.change(d, -1);
                auto mask = s.masks();
                s.change(d, 1);
                if (!(mask.win & live))
                    continue;
                if (verify) {
                    auto test = h;
                    --test[d];
                    if (std::accumulate(test.begin(), test.end(), 0) + 3 * int(packs.size()) != 13)
                        throw std::logic_error("wrong post-hand size");
                    for (int i = 0; i < 27; i++)
                        if (pool.n[i] > (i == incoming)) {
                            ++test[i];
                            int p = points(test, packs, -1);
                            --test[i];
                            if (bool(p) != bool(mask.win & (1u << i)) ||
                                (p == 6) != bool(mask.high & (1u << i)))
                                throw std::logic_error("incorrect post-hand wait");
                        }
                }
                auto q = wait(mask, incoming, d);
                for (int k = 0; k < 3; k++)
                    if (q[k].utility() > best[k].utility())
                        best[k] = q[k];
            }
        return best;
    }
    Value solve() const {
        array<vector<Branch>, 3> choices;
        for (int t = 0; t < 27; t++)
            if (pool.n[t]) {
                auto h = hand;
                auto drawState = state;
                drawState.change(t, 1);
                ++h[t];
                auto draw = select(drawState, h, t, input.v.packs);
                Stages pung{}, chow{};
                if (hand[t] >= 2) {
                    auto s = state;
                    s.change(t, -2);
                    s.claim(t, false);
                    auto r = hand;
                    r[t] -= 2;
                    auto p = input.v.packs;
                    p.push_back({2, t, 1});
                    pung = select(s, r, t, p);
                }
                for (int c = t - 1; c <= t + 1; c++)
                    if (c >= 0 && t / 9 == c / 9 && c % 9 >= 1 && c % 9 <= 7) {
                        int a = c - 1 + (t == c - 1), b = c + 1 - (t == c + 1);
                        if (!hand[a] || !hand[b])
                            continue;
                        auto s = state;
                        s.change(a, -1);
                        s.change(b, -1);
                        s.claim(c, true);
                        auto r = hand;
                        --r[a];
                        --r[b];
                        auto p = input.v.packs;
                        p.push_back({1, c, 1});
                        auto q = select(s, r, t, p);
                        for (int k = 0; k < 3; k++)
                            if (q[k].utility() > chow[k].utility())
                                chow[k] = q[k];
                    }
                float left = std::clamp(pool.chi[t] / std::max(3 * pool.give[t], 1.e-6f), 0.f, 1.f);
                for (int k = 0; k < 3; k++) {
                    auto best = chow[k].utility() > pung[k].utility() ? chow[k] : pung[k];
                    choices[k].push_back({own[t][k], draw[k]});
                    choices[k].push_back({(1 - left) * give[t][k], pung[k]});
                    choices[k].push_back({left * give[t][k], best});
                }
            }
        Value result{};
        // Four substeps per window allow passing a weak call when waiting is preferable.
        for (int k = 2; k >= 0; k--)
            for (int step = 0; step < 4; step++) {
                Value sum{};
                float lambda = 0;
                for (auto &b : choices[k])
                    if (b.payoff.utility() > result.utility()) {
                        sum.add(b.payoff, b.rate);
                        lambda += b.rate;
                    }
                if (lambda > 0) {
                    float f = -std::expm1(-.25f * lambda);
                    auto old = result;
                    result.add(old, -f);
                    result.add(sum, f / lambda);
                }
            }
        if (!std::isfinite(result.gain) || result.win > 1.0001f || result.big > result.win + .0001f)
            throw std::logic_error("invalid estimate");
        return result;
    }
};
inline bool eligible(const View &v) {
    if (v.actor != v.seat || v.left[0] < 4 || v.legal.size() < 2 || v.lack[v.seat] >= 0)
        return false;
    return std::all_of(v.legal.begin(), v.legal.end(), [](auto &a) { return a.find("PLAY ") == 0; });
}
struct Pair {
    int original = -1, alt = -1;
    array<float, 256> features{};
    explicit Pair(const View &v, const string &base, bool verify = false) {
        if (!eligible(v))
            return;
        int t = parse(base.substr(5));
        unsigned live = 0;
        for (int i = 0; i < 27; i++)
            if (v.hand[i] + v.visible[i] < 4)
                live |= 1u << i;
        waits::State shape(v.hand, v.packs);
        shape.change(t, -1);
        if (shape.masks().win & live)
            return;
        shape.change(t, 1);
        Inputs input(v);
        auto possible = targets::estimate(v.hand, v.packs, input.state.pool);
        bool near = false;
        for (auto &r : {possible.pungs, possible.flush, possible.pairs})
            near |= r.sum[1] > 0 || r.sum[2] > 0;
        if (!near)
            return;
        auto x = actor::Observation(v).choices();
        original = std::find(v.legal.begin(), v.legal.end(), base) - v.legal.begin();
        auto value = [&](int i) {
            int d = parse(v.legal[i].substr(5));
            Search s(input, d, verify);
            auto q = s.solve();
            auto &r = s.danger[d];
            q.gain -= r[0] + 5 * r[1];
            q.risk += r[0];
            return q;
        };
        auto a = value(original);
        float score = -1.e20f;
        Value b{};
        for (int i = 0; i < int(x.size()); i++)
            if (i != original) {
                int d = parse(v.legal[i].substr(5));
                shape.change(d, -1);
                auto m = shape.masks();
                shape.change(d, 1);
                if (m.win & live)
                    continue;
                auto q = value(i);
                if (q.big <= a.big + .002f)
                    continue;
                float z = q.utility() + .06f * actor::forward(x[i], 785)[0];
                if (z > score) {
                    score = z;
                    alt = i;
                    b = q;
                }
            }
        if (alt < 0)
            return;
        int pos = 0;
        auto add = [&](float q) { features.at(pos++) = q; };
        for (int j : {original, alt}) {
            for (int k = 0; k < 96; k++)
                add(x[j][k]);
            for (auto q : transition::estimate(x[j], 794))
                add(q);
            auto &r = j == original ? a : b;
            for (float q : {r.gain, r.win, r.big, r.self, r.highSelf, r.risk, r.utility(),
                            actor::forward(x[j], 785)[0]})
                add(q);
        }
        for (int j = 0; j < 8; j++)
            add(features[216 + j] - features[104 + j]);
        for (int j = 0; j < 8; j++)
            add(features[208 + j] - features[96 + j]);
        for (auto j : {original, alt})
            for (int k = 212; k < 220; k++)
                add(x[j][k]);
        if (pos != 256)
            throw std::logic_error("width");
    }
};
} // namespace mingju::regional::arrival::two
