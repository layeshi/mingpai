#include "position.hpp"
#include "../cs_chance.hpp"
#include "../actor/returns.hpp"
#include "practice.hpp"
#include <fstream>
using namespace mingju;
using namespace mingju::regional;
namespace {
struct Ending {
    sampled::Outcome y{};
    sampled::Pair control{};
    array<float, 8> events{};
};
Ending finish(regional::Table g, int seat, const Replies &r) {
    g.advance(r);
    Ending out;
    bool first = true;
    while (!g.done()) {
        auto v = g.view(seat);
        if (v.phase == "DRAW") {
            out.events[1] += v.actor == seat;
            out.events[2] += v.actor != seat;
            if (first) {
                if (v.actor == seat) {
                    out.events[3] = 1;
                    first = false;
                } else
                    out.events[4]++;
            }
        }
        sampled::observe(g, seat, out.control);
        auto reply = sampled::opponents(g, seat);
        reply[seat] = actor::historical(v, 5);
        if (v.legal.size() > 1 && v.actor != seat)
            out.events[5]++;
        if (first && (reply[seat] == "PENG" || reply[seat].find("CHI ") == 0))
            out.events[6]++;
        g.advance(reply);
    }
    out.events[0] = g.scores()[seat];
    out.y = sampled::utility(g, seat);
    return out;
}
void run(int seed, std::ofstream &out) {
    int seat = seed % 4;
    regional::Table g(false, shuffleWall(108, seed));
    while (!g.done()) {
        auto v = g.view(seat);
        auto r = sampled::opponents(g, seat);
        r[seat] = actor::historical(v, 5);
        bool candidate = v.legal.size() > 1 && r[seat].find("PLAY ") == 0 && v.left[0] > 0;
        g.advance(r);
        if (!candidate || g.done())
            continue;
        auto reply = sampled::opponents(g, seat);
        reply[seat] = "PASS";
        int s = -1;
        bool won = false;
        for (int i = 0; i < 4; i++) {
            won |= reply[i] == "HU";
            if (reply[i] == "PENG")
                s = i;
        }
        if (won || s < 0)
            continue;
        if (g.view(s).phase != "PLAY" || g.view(s).actor != seat)
            throw std::logic_error("phase");
        actor::indexOf(g.view(s), "PASS");
        int t = parse(r[seat].substr(5));
        if (t % 3 == 1 || v.hand[t] > 2)
            throw std::logic_error("unexpected pung");
        auto choices = actor::Observation(v).choices();
        auto x = choices[actor::indexOf(v, r[seat])];
        auto obs = tablemodel::encode(v);
        auto estimate = tablemodel::inferTable(obs);
        auto features = tablemodel::context(v, obs, estimate, t);
        auto factual = finish(g, seat, reply);
        reply[s] = "PASS";
        auto skipped = finish(g, seat, reply);
        array<float, 8> meta{float(seed - 153710000),
                             float(seat),
                             float((s + 4 - seat) % 4),
                             float(t),
                             float(v.left[0]),
                             float(v.packs.size()),
                             float(v.phase == "DISCARD"),
                             float(v.hand[t])};
        static_assert(sizeof(Ending) == 32 * sizeof(float));
        out.write((char *)x.data(), sizeof(x));
        out.write((char *)features.data(), sizeof(features));
        out.write((char *)meta.data(), sizeof(meta));
        out.write((char *)&factual, sizeof(Ending));
        out.write((char *)&skipped, sizeof(Ending));
        return;
    }
}
} // namespace
int main(int argc, char **argv) {
    if (argc != 4)
        return 2;
    int first = std::stoi(argv[1]), n = std::stoi(argv[2]);
    if (first < 153700000 || n < 1 || first > 154000000 - n)
        return 2;
    std::ofstream out(argv[3], std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    for (int i = 0; i < n; i++)
        run(first + i, out);
    out.close();
}
