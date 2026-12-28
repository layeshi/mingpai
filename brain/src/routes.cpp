#include "b14.hpp"
#include "regional.hpp"
#include "suit_fit.hpp"
#include <algorithm>
#include <cmath>

namespace mingju::regional {
using namespace fit;
namespace {
// Counts for one suit, before allowing any hypothetical change to the public pool.
struct Route {
    int tiles = 0, types = 0, pairs = 0, triples = 0, livePairs = 0, pairOuts = 0, soloOuts = 0,
        fresh = 0;
    int key = 0, unseen = 0, supply = 0, busy = 0, shown = 0, chi = 0, peng = 0;
    float alone = 0, claim = 0;
};
} // namespace
RouteInput routeInput(const View &v, const Counts &h, const vector<Pack> &packs) {
    auto parent = handInput(v, h, packs);
    RouteInput result{};
    std::copy(parent.begin(), parent.end(), result.begin());
    int missing = v.lack[v.seat], k = 4 - int(packs.size());
    Route suit[3];
    int active = 0, pressure = 0, clear = 0, next = 0;
    for (int s = 0; s < 4; s++)
        if (s != v.seat && !v.retired[s]) {
            ++active;
            int open = 0, free = 0;
            if (v.lack[s] >= 0)
                ++suit[v.lack[s]].supply;
            for (int t = 0; t < 27; t++) {
                open += v.exposed[s][t];
                free += (t / 9 != v.lack[s]) * v.discarded[s][t];
                suit[t / 9].busy += v.exposed[s][t];
                suit[t / 9].shown += v.discarded[s][t];
            }
            clear += free > 0;
            pressure = std::max(open, pressure);
            next += free;
        }
    int fixed = 0, gang = 0, upgrade = 0;
    auto unseen = [&](int t) { return 4 - v.hand[t] - v.visible[t]; };
    for (auto p : packs) {
        fixed |= 1 << (p.tile / 9);
        upgrade += p.type == 2 && unseen(p.tile);
    }
    int solo = 0, fresh = 0, livePairs = 0, jiang = 0, eyes = 0, eyeOuts = 0, odd = 0;
    int waits = 0, terminal = 0, jiangWait = 0, bigOuts = 0, fly = 0;
    int openOuts = 0, pengOuts = 0, normalSupply = 0, pairSupply = 0;
    float alone = 0, claim = 0, waitQuality = 0;
    Suit shapesBySuit[3]{};
    unsigned canChi = 0, canPeng = 0;
    for (int s = 0; s < 3; s++)
        if (s != missing) {
            auto &r = suit[s];
            for (int i = 0; i < 9; i++) {
                int t = s * 9 + i, n = h[t], u = unseen(t);
                r.tiles += n;
                r.key += n * power[i];
                r.unseen += u;
                if (i < 7)
                    for (int j = 0; j < 3; ++j)
                        if (h[t + (j + 1) % 3] && h[t + (j + 2) % 3])
                            canChi |= 1u << (t + j);
                if (!n)
                    continue;
                r.types++;
                r.pairs += n >= 2;
                r.triples += n >= 3;
                jiang += i % 3 == 1;
                eyes += n >= 2 && i % 3 == 1;
                eyeOuts += (n == 1 && i % 3 == 1) * u;
                gang += n == 3 && u;
                const float edge = std::abs(i - 4) / 4.f;
                if (n == 1) {
                    r.soloOuts += u;
                    solo += u;
                    fresh += u == 3;
                    r.fresh += u == 3;
                    r.alone += edge * u;
                    alone += edge * u;
                    odd += u > 0;
                }
                if (n == 2) {
                    canPeng |= 1u << t;
                    r.livePairs += u > 0;
                    livePairs += u > 0;
                    r.pairOuts += u;
                    pairSupply += u * r.supply;
                    r.claim += edge * u;
                    claim += edge * u;
                }
            }
            shapesBySuit[s] = shapes(r.key);
        }
    auto ordinary = allocate(shapesBySuit, k, missing);
    unsigned waitsMask = 0;
    if (parent[36]) {
        waitsMask = ordinary.improve;
        if (parent[12] || parent[20] || parent[24]) {
            for (int s = 0; s < 3; s++)
                if (s != missing) {
                    if (parent[12] && (!fixed || fixed == (1 << s)))
                        waitsMask |= shapesBySuit[s].fit[k][Any].improve << (9 * s);
                    for (int t = 9 * s; t < 9 * s + 9; t++)
                        if (h[t] && h[t] <= 3)
                            waitsMask |= 1u << t;
                }
        }
    }
    auto cards = h;
    int best = -1;
    Route pure{};
    for (int s = 0; s < 3; s++)
        if (s != missing) {
            auto &r = suit[s];
            unsigned flush = shapesBySuit[s].fit[k][Any].improve;
            for (int t = 9 * s; t < 9 * s + 9; t++) {
                int u = unseen(t);
                if (!u)
                    continue;
                unsigned bit = 1u << t;
                if (ordinary.improve & bit) {
                    openOuts += ((canChi & bit) != 0) * u;
                    pengOuts += ((canPeng & bit) != 0) * u;
                    normalSupply += u * r.supply;
                }
                if (flush & (1u << (t % 9))) {
                    r.chi += ((canChi & bit) != 0) * u;
                    r.peng += ((canPeng & bit) != 0) * u;
                }
                if (waitsMask & bit) {
                    ++cards[t];
                    int amount = points(cards, packs, missing, v.gold);
                    --cards[t];
                    if (!amount)
                        continue;
                    waits += u;
                    terminal += (t % 9 == 0 || t % 9 == 8) * u;
                    jiangWait += (t % 3 == 1) * u;
                    bigOuts += amount * u;
                    fly += (v.lastDiscard[t] > 0) * u;
                    waitQuality += std::abs(t % 9 - 4) * u;
                }
            }
            int fit = shapesBySuit[s].fit[k][Any].held * 100 + r.tiles * 5 + r.supply;
            if ((!fixed || fixed == (1 << s)) && fit > best) {
                best = fit;
                pure = r;
            }
        }
    const auto &p = pure;
    // 48-65: viable flush, including the possibility of all triplets in that suit.
    // 66-83: claimable improvements, singletons, eyes and added kongs.
    // 84-95: wait quality, table pressure and remaining draws.
    std::array<float, 48> extra{
        p.tiles / 13.f,
        p.types / 9.f,
        p.pairs / 4.f,
        p.triples / 3.f,
        p.livePairs / 4.f,
        p.pairOuts / 6.f,
        p.soloOuts / 15.f,
        p.fresh / 5.f,
        p.busy / 9.f,
        p.shown / 15.f,
        p.chi / 18.f,
        p.peng / 6.f,
        p.claim / 5.f,
        p.alone / 10.f,
        (13 - 3 * int(packs.size()) - p.tiles) / 13.f,
        float(p.tiles + 3 * int(packs.size()) >= 10),
        float(p.tiles + 3 * int(packs.size()) >= 12),
        (3 * k + 2 - std::min(p.types, k + 1) - std::min(p.pairs, k + 1) - std::min(p.triples, k)) /
            12.f,
        solo / 30.f,
        fresh / 9.f,
        alone / 20.f,
        claim / 6.f,
        livePairs / 5.f,
        odd / 9.f,
        jiang / 6.f,
        eyes / 3.f,
        eyeOuts / 12.f,
        gang / 2.f,
        upgrade / 2.f,
        openOuts / 18.f,
        pengOuts / 7.f,
        normalSupply / 40.f,
        pairSupply / 12.f,
        float(eyes == 0),
        float(eyes == 1),
        float(livePairs >= 2),
        terminal / 6.f,
        jiangWait / 6.f,
        bigOuts / 40.f,
        fly / 6.f,
        waitQuality / 30.f,
        float(waits >= 6),
        float(waits >= 2),
        pressure / 12.f,
        clear / 3.f,
        next / 30.f,
        v.left[0] / float((1 + active) * 20),
        float(v.left[0] <= active)};
    std::copy(extra.begin(), extra.end(), result.begin() + 48);
    return result;
}
} // namespace mingju::regional
