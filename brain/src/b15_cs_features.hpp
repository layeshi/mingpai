// Additional Changsha player-view predictions. Included in the route evaluator
// to reuse the immutable B14 afterstate and opportunity estimators.
#include "csDanger.inc"
balance::Choice describeCS(const View &v, const Counts &h, const vector<Pack> &p, const Cost *costs,
                           int t, const string &a, float rating, const plans::Supply *pool, int fast) {
    auto x = contextual(v, h, p, costs, t, a, pool, fast);
    float prior = std::inner_product(x.begin(), x.end(), cfWeights[3], 0.f) -
                  .2f * (x[180] + 5 * x[181]) - .01f * (x[190] + x[189]);
    // The 203..255 interaction terms are replaced by new predictors.
    int j = 203;
    auto add = [&](float z) { x.at(j++) = z; };
    add(prior);
    add(rating);
    float loss = 0, large = 0;
    for (int i = 1; i <= 3; i++) {
        int s = (v.seat + i) % 4;
        array<float, 8> y{};
        if (t >= 0)
            y = infer<8>(balance::risk(v, s, t), csDanger);
        for (int k : {0, 1, 3, 4, 5, 6})
            add(y[k]);
        loss += y[0];
        large += y[1];
    }
    add(loss);
    add(large);
    add(t >= 0 ? unseen(v, t) / 4.f : 0);
    add(t >= 0 && v.lastDiscard[t] > 0);
    add(t >= 0 && h[t] == 0);
    add(t >= 0 && h[t] == 1);
    add(t >= 0 && h[t] >= 2);
    add(t >= 0 && t % 3 == 1);
    add(t >= 0 ? t / 26.f : 0);
    add(t >= 0 ? std::abs(t % 9 - 4) / 4.f : 0);
    add(t >= 0 ? costs[t].release : 0);
    add(a == "PASS" && v.seat == (v.actor + 1) % 4);
    add(a == "PASS" && v.seat == (v.actor + 2) % 4);
    add(v.actor == v.seat);
    add(v.phase == "DISCARD");
    add(v.phase == "DRAW");
    add(v.left[0] < 4);
    add(v.left[0] < 9);
    add(v.left[0] < 16);
    int k = 4 - p.size();
    int mask = 0, open = 0;
    for (auto &g : p) {
        mask |= 1 << (g.tile / 9);
        open += g.type == 1;
    }
    int dominant = 0;
    float safe = 0, bad = 0, very = 0, sum = 0, backup = 0, accessible = 0, best = 0, live = 0;
    float draw = 0, give = 0, improve = 0;
    for (int s = 0; s < 3; s++) {
        int n = 0, key = 0;
        for (int i = 0; i < 9; i++) {
            int z = s * 9 + i;
            n += h[z];
            key += h[z] * fit::power[i];
            if (!h[z])
                continue;
            float r = costs[z].hit + 5 * costs[z].big;
            safe += (r < .012f);
            bad += (r > .06f);
            very += (r > .18f);
            sum += r;
            backup += (r < .012f) * h[z];
            accessible += costs[z].release * (h[z] >= 2);
        }
        if (mask && mask != (1 << s))
            continue;
        auto f = fit::shapes(key).fit[k][fit::Any];
        float rank = n + f.held;
        if (rank > best) {
            best = rank;
            dominant = n;
            live = draw = give = improve = 0;
            for (int i = 0; i < 9; i++) {
                int z = s * 9 + i;
                live += unseen(v, z);
                if (f.improve & (1u << i)) {
                    draw += costs[z].drawAdjustment;
                    give += costs[z].release;
                    improve += unseen(v, z);
                }
            }
        }
    }
    for (float z :
         {safe / 10, bad / 10, very / 10, sum, backup / 10, accessible, best / 26, dominant / 13.f,
          live / 30, draw, give, improve / 25, open / 4.f, x[180] + 5 * x[181]})
        add(z);
    return {a, t, x, prior, h, p};
}
