#pragma once
#include "b14.hpp"
#include "forecast.hpp"
#include "regional.hpp"
#include "suit_fit.hpp"
#include "value_net.hpp"
#include <numeric>
namespace mingju::regional::plans {
#include "b14_supply.inc"
#include "b14_weights.inc"
using Features = array<float, 216>;
// Convert estimates for the remaining stock and for public discards into
// opportunity weights. The real next tile never appears in the inputs.
struct Supply {
    float draw[27]{}, give[27]{}, chi[27]{}, fast[27]{}, risk[27]{};
    int n[27]{};
    explicit Supply(const View &v) {
        float total = 0, d = 0, c = 0, r = 0;
        for (int i = 0; i < 27; i++) {
            int u = n[i] = 4 - v.hand[i] - v.visible[i];
            auto y = infer<6>(probabilityInput(v, i), supplyWeights);
            risk[i] = y[4] + 5 * y[5];
            if (!u)
                continue;
            total += draw[i] = u * y[0];
            d += give[i] = y[1];
            c += chi[i] = y[3];
            r += fast[i] = y[2];
        }
        for (int i = 0; i < 27; i++) {
            draw[i] /= std::max(.01f, total);
            give[i] /= std::max(.01f, d);
            chi[i] /= std::max(.01f, c);
            fast[i] /= std::max(.01f, r);
        }
    }
    Features describe(const View &v, Counts h, const vector<Pack> &p) const {
        Features x{};
        auto base = routeInput(v, h, p);
        std::copy(base.begin(), base.end(), x.begin());
        int pos = base.size();
        auto add = [&](float z) { x.at(pos++) = z; };
        for (auto z : infer<8>(base, csRoutes))
            add(z);
        for (auto z : changshaParent(handInput(v, h, p)))
            add(z);
        int k = 4 - int(p.size()), fixed = 0;
        for (auto z : p)
            fixed |= 1 << (z.tile / 9);
        fit::Suit shapes[3]{};
        unsigned chow = 0, pair = 0, one = 0, odd = 0, jiang = 0;
        int count[3]{}, trips = 0, pairs = 0;
        float cost = 0, backup = 0, bad = 0, live = 0, available = 0;
        for (int s = 0; s < 3; s++) {
            int key = 0;
            for (int i = 0; i < 9; i++) {
                int t = s * 9 + i;
                count[s] += h[t];
                key += h[t] * fit::power[i];
                if (i < 7)
                    for (int j = 0; j < 3; j++)
                        if (h[t + (j + 1) % 3] && h[t + (j + 2) % 3])
                            chow |= 1u << (t + j);
                if (!h[t])
                    continue;
                if (h[t] == 2) {
                    pair |= 1u << t;
                    ++pairs;
                }
                if (h[t] == 1)
                    one |= 1u << t;
                if (h[t] % 2)
                    odd |= 1u << t;
                if (i % 3 == 1)
                    jiang |= 1u << t;
                trips += h[t] >= 3;
                cost += risk[t];
                backup += risk[t] < .012f;
                bad += risk[t] > .08f;
                live += h[t] == 2 && n[t] > 0;
                available += h[t] == 2 && n[t] == 2;
            }
            shapes[s] = fit::shapes(key);
        }
        auto normal = fit::allocate(shapes, k, -1);
        float best = -1e6f;
        unsigned flush = 0, all = 0;
        int dominant = 0, held = 0;
        for (int s = 0; s < 3; s++)
            if (!fixed || fixed == (1 << s)) {
                auto a = shapes[s].fit[k][fit::Any];
                float score = a.held * 10 + count[s];
                if (score > best) {
                    best = score;
                    dominant = count[s];
                    held = a.held;
                    flush = a.improve << (9 * s);
                    all = 511u << (9 * s);
                }
            }
        add(dominant / 13.f);
        add(held / 14.f);
        add(cost);
        add(backup / 8);
        add(bad / 8);
        add(live / 4);
        add(available / 4);
        add(trips / 4.f);
        add(pairs / 6.f);
        add((k - trips - pairs) / 5.f);
        auto stats = [&](unsigned mask) {
            float a = 0, b = 0, c = 0, d = 0, e = 0, f = 0, g = 0;
            for (; mask; mask &= mask - 1) {
                int t = __builtin_ctz(mask);
                a += draw[t];
                b += give[t];
                c += fast[t];
                d += ((chow >> t) & 1) * chi[t];
                e += ((pair >> t) & 1) * give[t];
                f += ((pair >> t) & 1) * fast[t];
                g += draw[t] * give[t];
            }
            for (float z : {a, b, c, d, e, f, g * 10})
                add(z);
        };
        for (auto mask : {normal.improve, flush, all, pair, one, odd, one & jiang, all & pair,
                          all & one, all & chow})
            stats(mask);
        float a = 0, b = 0, c = 0, d = 0, e = 0, f = 0;
        if (base[36]) {
            for (int t = 0; t < 27; t++)
                if (n[t]) {
                    ++h[t];
                    int pay = points(h, p, -1);
                    --h[t];
                    if (!pay)
                        continue;
                    a += draw[t];
                    b += give[t];
                    c += fast[t];
                    d += draw[t] * pay;
                    e += give[t] * pay;
                    f += fast[t] * pay;
                }
        }
        for (float z : {a, b, c, d, e, f})
            add(z);
        // Approximate chance of collecting enough pairs/triplets at three
        // horizons. The network learns the correction for turn interruptions.
        for (float horizon : {2.f, 5.f, 9.f}) {
            float dist[6][7]{};
            dist[0][0] = 1;
            for (int i = 0; i < 27; i++)
                if (h[i] && h[i] < 3) {
                    float take = 1 - std::exp(-draw[i] * horizon);
                    float claim = 1 - std::exp(-(draw[i] + 3 * give[i]) * horizon);
                    float triple = h[i] == 2 ? claim : (n[i] > 1 ? take * claim * .45f : 0);
                    float duo = (h[i] == 2 ? 1 : take) - triple;
                    for (int j = 4; j >= 0; j--)
                        for (int l = 5; l >= 0; l--) {
                            auto z = dist[j][l];
                            dist[j][l] = z * (1 - duo - triple);
                            dist[j + 1][l] += z * triple;
                            dist[j][l + 1] += z * duo;
                        }
                }
            float ready = 0, complete = 0, close = 0, almost = 0;
            for (int j = 0; j <= 5; j++)
                for (int l = 0; l <= 6; l++) {
                    int left = k - trips - j;
                    int need = std::max(0, left) + std::max(0, left + 1 - l);
                    if (left < 0)
                        need = 0;
                    float z = dist[j][l];
                    complete += z * (need == 0);
                    ready += z * (need <= 1);
                    close += z * (need <= 2);
                    almost += z * (need <= 3);
                }
            for (float z : {complete, ready, close, almost, 1 - std::exp(-horizon * (a + 3 * b)),
                            1 - std::exp(-horizon * (d + 3 * e))})
                add(z);
        }
        return x;
    }
};
} // namespace mingju::regional::plans
