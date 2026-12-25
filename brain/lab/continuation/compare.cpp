#include "profiles.hpp"
#include "../cs_chance.hpp"
#include "practice.hpp"
#include <fstream>
using namespace mingju;
using namespace mingju::regional;
namespace {
struct End {
    sampled::Outcome y{};
    sampled::Pair correction{};
    array<float, 8> meta{};
};
End finish(regional::Table g, int seat, Replies r, bool continuePlan) {
    End out;
    g.advance(r);
    while (!g.done()) {
        sampled::observe(g, seat, out.correction);
        auto v = g.view(seat);
        r = sampled::opponents(g, seat);
        r[seat] = actor::historical(v, 5);
        if (continuePlan && reach::eligible(v)) {
            reach::Decision q(v, r[seat]);
            if (q.changed()) {
                r[seat] = v.legal[q.other];
                out.meta[1]++;
                out.meta[2 + q.metric[q.other].family]++;
            }
        }
        g.advance(r);
    }
    out.y = sampled::utility(g, seat);
    out.meta[0] = g.scores()[seat];
    return out;
}
void game(int seed, std::ofstream &out) {
    int seat = seed % 4;
    regional::Table g(false, shuffleWall(108, seed));
    while (!g.done()) {
        auto v = g.view(seat);
        auto r = sampled::opponents(g, seat);
        r[seat] = actor::historical(v, 5);
        if (reach::eligible(v)) {
            reach::Decision q(v, r[seat]);
            if (q.changed()) {
                auto x = reach::profile(v, q);
                array<float, 8> meta{float(seed - 153320000), float(seat),
                                     float(q.chosen),         float(q.other),
                                     float(v.legal.size()),   float(v.left[0]),
                                     float(q.best),           float(q.metric[q.other].family)};
                auto base = finish(g, seat, r, false);
                r[seat] = v.legal[q.other];
                auto once = finish(g, seat, r, false), always = finish(g, seat, r, true);
                if (!always.meta[1] && (once.y != always.y || once.correction != always.correction ||
                                        once.meta != always.meta))
                    throw std::logic_error("outcome changed without intervention");
                static_assert(sizeof(End) == 32 * sizeof(float));
                out.write((char *)x.data(), sizeof(x));
                out.write((char *)meta.data(), sizeof(meta));
                for (auto &p : {base, once, always})
                    out.write((const char *)&p, sizeof(End));
                return;
            }
        }
        g.advance(r);
    }
}
} // namespace
int main(int argc, char **argv) {
    if (argc != 4)
        return 2;
    int first = std::stoi(argv[1]), n = std::stoi(argv[2]);
    if (first < 153310000 || n <= 0 || first > 153384000 - n)
        return 2;
    std::ofstream out(argv[3], std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    for (int i = 0; i < n; i++)
        game(first + i, out);
    out.close();
}
