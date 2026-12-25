#pragma once
#include "../../src/b15_belief.hpp"
#include "../../src/b15_waits.hpp"
namespace mingju::regional::belief {
using Cards = array<int, 27>;
using Board = array<array<Input, 27>, 3>;
using Profile = array<float, 96>;
// A hand is a hypothesis at inference. Its likelihood depends only on that hypothesis
// and one seat's public observations, never on the concealed state of a live game.
struct Context {
    vector<Pack> packs;
    unsigned passed = 0, held = 0;
    float win[27]{}, big[27]{}, exposed[27]{}, old[27]{}, played[27]{}, late = 0;
    explicit Context(const array<Input, 27> &x) {
        late = 1 - x[0][224];
        for (int t = 0; t < 27; t++) {
            if (x[t][271])
                packs.push_back({2, t, 1});
            if (x[t][270])
                passed |= 1u << t;
            if (x[t][262] > 0)
                held |= 1u << t;
            win[t] = std::log1p(120 * x[t][0]);
            big[t] = std::log1p(300 * x[t][1]);
            exposed[t] = x[t][263];
            old[t] = x[t][256] * 3;
            played[t] = x[t][170 + 6 * (t % 9) + 1] * 3;
        }
    }
    Profile encode(const Cards &h) const {
        Counts counts{};
        int pairs = 0, triples = 0, odd = 0, duos = 0, runs = 0, n2 = 0, n1 = 0, alone = 0, ends = 0;
        int must = 0, suit[3]{}, spent = 0, rejected = 0, isolatedPair = 0, gaps = 0;
        float oldSum = 0, oldPairs = 0, revealed = 0;
        for (int t = 0; t < 27; t++)
            if (h[t]) {
                counts[t] = h[t];
                suit[t / 9] += h[t];
                pairs += h[t] >= 2;
                triples += h[t] >= 3;
                odd += h[t] % 2;
                duos += h[t] / 2;
                ends += t % 9 == 0 || t % 9 == 8;
                must += t % 3 == 1 && h[t] >= 2;
                spent += played[t] > 0;
                rejected += h[t] >= 2 && t % 3 != 1 && (passed & (1u << t));
                oldSum += old[t] * h[t];
                oldPairs += old[t] * (h[t] >= 2);
                revealed += exposed[t] * h[t];
                bool close = false;
                for (int i : {-2, -1, 1, 2})
                    if (t + i >= 0 && (t + i) / 9 == t / 9 && h[t + i])
                        close = true;
                alone += !close && h[t] == 1;
                isolatedPair += !close && h[t] == 2;
                n1 += t % 9 < 8 && h[t + 1];
                n2 += t % 9 < 7 && h[t + 2];
                gaps += t % 9 < 7 && h[t + 2] && !h[t + 1];
                runs += t % 9 < 7 && h[t + 2] && h[t + 1];
            }
        for (auto &p : packs)
            suit[p.tile / 9] += 3;
        auto mask = waits::State(counts, packs).masks();
        for (auto &p : packs)
            if (h[p.tile]) {
                mask.win &= ~(1u << p.tile);
                mask.high &= ~(1u << p.tile);
            }
        float prob = 0, high = 0;
        for (auto bits = mask.win; bits; bits &= bits - 1) {
            int t = __builtin_ctz(bits);
            prob += win[t];
            if (mask.high & (1u << t))
                high += big[t];
        }
        Profile f{};
        int j = 0;
        for (float z : {float(pairs),
                        float(triples),
                        float(odd),
                        float(duos),
                        float(ends),
                        float(must),
                        float(n1),
                        float(n2),
                        float(runs),
                        float(gaps),
                        float(alone),
                        float(alone == 0),
                        float(isolatedPair),
                        float(*std::max_element(suit, suit + 3)),
                        float(*std::min_element(suit, suit + 3)),
                        float(spent),
                        float(rejected),
                        oldSum,
                        oldPairs,
                        revealed,
                        float(mask.win != 0),
                        float(mask.high != 0),
                        float(__builtin_popcount(mask.win)),
                        float(__builtin_popcount(mask.high)),
                        float((mask.win & passed) != 0),
                        float((mask.win & held) != 0),
                        float((mask.high & held) != 0),
                        prob,
                        high,
                        float(pairs + packs.size() >= 4),
                        float(pairs + packs.size() >= 5),
                        float(triples + packs.size() >= 3)}) {
            f[j] = z;
            f[32 + j] = z * late;
            f[64 + j] = z * (packs.size() / 4.f);
            ++j;
        }
        if (j != 32)
            throw std::logic_error("structure width");
        return f;
    }
};
inline Public reconstruct(const Board &x) {
    mingju::mcr::View dummy{};
    Public p(dummy);
    p.status = 0;
    p.remaining = 0;
    for (int t = 0; t < 27; t++) {
        p.unseen[t] = std::lround(4 * x[0][t][261]);
        p.remaining += p.unseen[t];
    }
    for (int s = 0; s < 3; s++) {
        p.slots[s] = std::lround(13 * x[s][0][258]);
        p.remaining -= p.slots[s];
    }
    return p;
}
} // namespace mingju::regional::belief
