#include "forecast.hpp"
#include "value.hpp"
#include <algorithm>

namespace mingju::regional {
using namespace mcr;
ForecastInput forecastInput(const View &v, int s, int t) {
    ForecastInput x{};
    auto base = riskInput(v, s, t);
    std::copy(base.begin(), base.end(), x.begin());
    int suit = t / 9, rank = t % 9;
    auto unseen = [&](int i) { return 4 - v.hand[i] - v.visible[i]; };
    auto &river = v.discarded[s];
    auto &melds = v.exposed[s];
    int colors[3]{}, shown[3]{}, remain[3]{}, safe = 0, other = 0, fresh = 0, links = 0, open = 0;
    int later = 0, low = 0, high = 0, edge = 0, free = 0, early = 0;
    for (int i = 0; i < 27; i++) {
        int n = unseen(i);
        colors[i / 9] += river[i];
        shown[i / 9] += melds[i];
        remain[i / 9] += n;
        if (i / 9 != v.lack[s]) {
            free += river[i];
            low += (i < t) * river[i];
            high += (i > t) * river[i];
            later +=
                (i > t && v.lastDiscard[i] && v.lastDiscard[i] >= v.lastTurn[s] - 6) * river[i];
            edge += (i % 9 == 0 || i % 9 == 8) * river[i];
            early += (i > t && v.lastDiscard[i] && v.lastDiscard[i] <= 12) * river[i];
            safe += v.lastDiscard[i] > v.lastTurn[s];
        }
        if (i / 9 == suit) {
            fresh += n == 4;
            if (i % 9 != 8)
                links += n * unseen(i + 1);
        } else if (i / 9 != v.lack[s])
            other += river[i];
        open += melds[i];
    }
    int supply = 0, active = 0;
    for (int j = 0; j < 4; j++)
        if (j != v.seat && !v.retired[j]) {
            ++active;
            supply += v.lack[j] == suit;
        }
    int a = (suit + 1) % 3, b = (suit + 2) % 3;
    auto miss = v.lack[s];
    std::array<float, 24> state{t / 26.f,
                                suit / 2.f,
                                rank / 8.f,
                                float(rank == 0 || rank == 8),
                                low / 10.f,
                                high / 10.f,
                                later / 4.f,
                                edge / 6.f,
                                early / 4.f,
                                free / 12.f,
                                other / 9.f,
                                miss < 0 ? 0.f : colors[miss] / 8.f,
                                std::max(colors[a], colors[b]) / 8.f,
                                std::max(shown[a], shown[b]) / 9.f,
                                remain[suit] / 30.f,
                                fresh / 8.f,
                                links / 80.f,
                                float(miss == suit),
                                supply / 3.f,
                                active / 3.f,
                                safe / 4.f,
                                open / 12.f,
                                float(unseen(t) == 0),
                                float(unseen(t) == 4)};
    std::copy(state.begin(), state.end(), x.begin() + 24);
    int i = 48;
    for (int d : {-2, -1, 1, 2}) {
        bool inside = rank + d >= 0 && rank + d < 9;
        x[i++] = inside ? unseen(t + d) / 4.f : -1.f;
        x[i++] = inside ? float(river[t + d] > 0) : 0;
        x[i++] = inside ? float(melds[t + d] > 0) : 0;
        x[i++] = inside ? float(v.lastDiscard[t + d] > v.lastTurn[s]) : 0;
    }
    return x;
}
// Inference needs only self and public information.
OpenInput probabilityInput(const View &v, int t) {
    OpenInput out{};
    int pos = 0;
    int i = t % 9, s = t / 9;
    auto add = [&](float x) { out[pos++] = x; };
    auto pool = [&](int j) { return 4 - v.hand[j] - v.visible[j]; };
    add(v.left[0] / 55.f);
    add(t / 26.f);
    add(s / 2.f);
    add(i / 8.f);
    add(std::abs(i - 4) / 4.f);
    add(i % 3 == 1);
    add(i == 0 || i == 8);
    add(pool(t) / 4.f);
    add(!v.lastDiscard[t]);
    int visible = 0, busy = 0;
    for (int j = 0; j < 27; j++) {
        visible += v.visible[j];
        busy += (j / 9 == s) * v.visible[j];
    }
    add(visible / 80.f);
    add(busy / 26.f);
    for (int j = 0; j < 9; j++)
        add(pool(s * 9 + j) / 4.f);
    for (int d = -3; d <= 3; d++)
        add((i + d < 0 || i + d >= 9) ? -1.f : pool(t + d) / 4.f);
    int next = 0;
    for (auto &n : v.lastTurn)
        next = std::max(next, n);
    add((next - v.lastDiscard[t]) / 55.f);
    for (int k = 1; k <= 3; k++) {
        int a = (v.seat + k) % 4;
        const auto &river = v.discarded[a], &melds = v.exposed[a];
        int all = 0, n = 0, open = 0, groups = 0, higher = 0, low = 0, same = 0, edge = 0,
            after = 0;
        for (int j = 0; j < 27; j++) {
            all += river[j];
            n += (j / 9 == s) * river[j];
            open += melds[j];
            groups += (j / 9 == s) * melds[j];
            higher += (j > t) * river[j];
            low += (j < t) * river[j];
            same += (j / 9 == s && j > t) * river[j];
            edge += (j % 9 == 0 || j % 9 == 8) * river[j];
            after += (j > t && v.lastDiscard[j] >= v.lastTurn[a] - 5) * river[j];
        }
        add(all / 14.f);
        add(n / 7.f);
        add(open / 12.f);
        add(groups / 9.f);
        add(open == groups);
        add(higher / 10.f);
        add(low / 10.f);
        add(same / 6.f);
        add(edge / 7.f);
        add(after / 4.f);
        add(v.lastDiscard[t] > v.lastTurn[a]);
        add(river[t]);
        add(melds[t] / 3.f);
        for (int d : {-2, -1, 1, 2}) {
            bool valid = i + d >= 0 && i + d < 9;
            add(valid ? river[t + d] : 0);
            add(valid ? melds[t + d] / 3.f : 0);
        }
        add(float(v.lastDiscard[t] > 0 && v.lastTurn[a] - v.lastDiscard[t] <= 5));
    }
    add(v.hand[t] / 4.f);
    add(v.visible[t] / 4.f);
    return out;
}
} // namespace mingju::regional
