#include "options.hpp"
#include "../cs_chance.hpp"
#include "practice.hpp"
#include <fstream>
using namespace mingju;
using namespace mingju::regional;
namespace {
struct End {
    sampled::Outcome y{};
    sampled::Pair adjustment{};
    array<float, 8> info{};
};
End settle(regional::Table g, int seat, const Replies &first, unsigned active, unsigned &matched,
           unsigned &liability) {
    End end;
    unsigned previous = 0, offer = 0;
    g.advance(first);
    while (!g.done()) {
        sampled::observe(g, seat, end.adjustment);
        auto v = g.view(seat);
        auto r = sampled::opponents(g, seat);
        r[seat] = actor::historical(v, 5);
        if (v.actor == seat && v.phase == "DRAW") {
            end.info[1]++;
            if (active & (1u << v.tile)) {
                matched |= 1u << v.tile;
                end.info[2]++;
                if (end.info[2] == 1)
                    end.info[3] = end.info[1];
                active &= ~(1u << v.tile);
            }
        }
        if (v.phase == "PLAY" && v.actor == seat && previous) {
            for (int k = 0; k < 4; k++)
                if (k != seat && r[k] == "HU")
                    liability = previous;
        }
        previous = 0;
        if (r[seat].find("PLAY ") == 0) {
            unsigned bit = 1u << parse(r[seat].substr(5));
            previous = active & bit;
            active &= ~bit;
        }
        g.advance(r);
        // Only count a claim that survived the other players' priority.
        if (balance::width::call(r[seat]) &&
            (g.done() || g.view(seat).actor != seat || g.view(seat).phase != "DISCARD"))
            continue;
        if (r[seat] == "PENG")
            end.info[4]++;
        if (r[seat].find("CHI ") == 0) {
            int center = parse(r[seat].substr(4));
            for (int j = center - 1; j <= center + 1; j++)
                if (j != v.tile)
                    active &= ~(1u << j);
            end.info[5]++;
        }
        if (r[seat] == "HU") {
            end.info[6] = v.fan.total;
            end.info[7] = v.actor != seat && bool(active & (1u << v.tile));
            if (end.info[7])
                offer = 1u << v.tile;
        }
    }
    end.y = sampled::utility(g, seat);
    if (!end.y[1])
        end.info[6] = end.info[7] = 0;
    if (end.y[1])
        matched |= offer;
    if (__builtin_popcount(matched) != end.info[2] + end.info[7] || (liability && !end.y[3]) ||
        (matched & liability))
        throw std::logic_error("retained tile outcomes");
    end.info[0] = g.scores()[seat];
    return end;
}
void game(int seed, std::ofstream &out) {
    int seat = seed % 4;
    regional::Table g(false, shuffleWall(108, seed));
    while (!g.done()) {
        auto v = g.view(seat);
        auto r = sampled::opponents(g, seat);
        r[seat] = actor::historical(v, 5);
        singles::Options o(v, r[seat]);
        if (o.ids.size() >= 2) {
            auto rows = singles::choices(v, o);
            unsigned initial = 0;
            for (auto i : o.ids)
                initial |= 1u << parse(v.legal[i].substr(5));
            for (size_t i = 0; i < rows.size(); i++) {
                auto &op = v.legal[o.ids[i]];
                int t = parse(op.substr(5));
                auto next = r;
                next[seat] = op;
                unsigned matched = 0, liability = 0;
                auto label = settle(g, seat, next, initial & ~(1u << t), matched, liability);
                array<float, 16> meta{float(seed - 154010000),
                                      float(seat),
                                      float(i),
                                      float(rows.size()),
                                      float(t),
                                      float(op == r[seat]),
                                      float(o.groups),
                                      float(o.complete),
                                      float(v.packs.size()),
                                      float(v.left[0]),
                                      float(v.phase == "DISCARD"),
                                      float(v.visible[t]),
                                      float(t % 3 == 1),
                                      float(v.legal.size())};
                // These masks are supervision for the other possible discards only.
                if (seed >= 154020000) {
                    for (size_t j = 0; j < o.ids.size(); j++) {
                        unsigned bit = 1u << parse(v.legal[o.ids[j]].substr(5));
                        if (matched & bit)
                            meta[14] += 1u << j;
                        if (liability & bit)
                            meta[15] += 1u << j;
                    }
                }
                static_assert(sizeof(End) == 32 * sizeof(float));
                out.write((char *)rows[i].data(), sizeof(singles::Input));
                out.write((char *)meta.data(), sizeof(meta));
                out.write((char *)&label, sizeof(label));
            }
            return;
        }
        g.advance(r);
    }
}
} // namespace
int main(int argc, char **argv) {
    if (argc != 4)
        return 2;
    int start = std::stoi(argv[1]), count = std::stoi(argv[2]);
    if (start < 154000000 || count < 1 || start > 154300000 - count)
        return 2;
    std::ofstream out(argv[3], std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    for (int i = 0; i < count; i++)
        game(start + i, out);
    out.close();
}
