#include "returns.hpp"
#include "player.hpp"
#include "practice.hpp"
using namespace mingju;
using namespace mingju::regional;
namespace {
using actor::Events;
using actor::Features;
using actor::Player;
Events estimate(const Features &x, const Player &critic) {
    auto z = balance::utility<224>(x, critic.params);
    float top = std::max(0.f, *std::max_element(z.begin(), z.end()));
    float total = std::exp(-top);
    for (float &q : z)
        total += q = std::exp(q - top);
    for (float &q : z)
        q /= total;
    return z;
}
size_t other(const vector<Features> &x, size_t a, std::mt19937 &gen) {
    vector<double> lw(x.size(), -1.e30);
    bool equal = gen() % 5 == 0;
    for (size_t i = 0; i < x.size(); i++)
        if (i != a)
            lw[i] = equal ? 0 : actor::forward(x[i], 785)[0] / 1.5;
    double m = *std::max_element(lw.begin(), lw.end());
    for (auto &q : lw)
        q = std::exp(q - m);
    size_t j = std::discrete_distribution<int>(lw.begin(), lw.end())(gen);
    if (j == a)
        throw std::logic_error("no alternative");
    return j;
}
struct Pair {
    Features x[2];
    array<float, 16> meta;
    Events next[2], result[2];
};
void branch(regional::Table g, Replies r, const Seats &policies, int seat, const Player &critic,
            Pair &p, bool complete) {
    g.advance(r);
    bool valued = false;
    while (!g.done()) {
        auto v = g.view(seat);
        r = actor::responses(g, policies);
        if (!valued && v.legal.size() > 1) {
            auto j = actor::indexOf(v, r[seat]);
            p.next[1] = estimate(actor::Observation(v).choices().at(j), critic);
            valued = true;
            if (!complete)
                return;
        }
        g.advance(r);
    }
    auto y = actor::classify(g, seat);
    if (!valued) {
        p.meta[11] = 1;
        p.next[1] = y;
    }
    if (complete)
        p.result[1] = y;
}
void record(int seed, const Player &critic, std::ofstream &out) {
    bool complete = seed >= 153138000 || seed < 153100000;
    std::mt19937 gen(seed + 612319);
    regional::Table g(false, shuffleWall(108, seed));
    int seat = seed % 4;
    auto policies = actor::lineup(seed);
    vector<Pair> data;
    while (!g.done()) {
        auto v = g.view(seat);
        auto r = actor::responses(g, policies);
        if (v.legal.size() > 1) {
            auto x = actor::Observation(v).choices();
            auto a = actor::indexOf(v, r[seat]), b = other(x, a, gen);
            if (!data.empty())
                data.back().next[0] = estimate(x[a], critic);
            Pair p{};
            p.x[0] = x[a];
            p.x[1] = x[b];
            p.meta = {float(seed - 153100000),
                      float(seat),
                      float(data.size()),
                      float(a),
                      float(b),
                      float(x.size()),
                      float(actor::kind(v.legal[a])),
                      float(actor::kind(v.legal[b])),
                      float(v.left[0]),
                      float(complete)};
            auto reply = r;
            reply[seat] = v.legal[b];
            branch(g, reply, policies, seat, critic, p, complete);
            data.push_back(p);
        }
        g.advance(r);
    }
    if (data.empty())
        return;
    auto label = actor::classify(g, seat);
    data.back().next[0] = label;
    data.back().meta[10] = 1;
    for (auto &p : data) {
        p.result[0] = label;
        p.meta[12] = g.scores()[seat];
        static_assert(sizeof(Pair) == 496 * sizeof(float));
        out.write((char *)&p, sizeof(p));
    }
}
} // namespace
int main(int argc, char **argv) {
    if (argc != 5)
        return 2;
    Player critic(argv[1]);
    int first = std::stoi(argv[2]), n = std::stoi(argv[3]);
    if (first < 153090000 || n <= 0 || first > 153140000 - n)
        return 2;
    std::ofstream out(argv[4], std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    for (int i = 0; i < n; i++)
        record(first + i, critic, out);
    out.close();
}
