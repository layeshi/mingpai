#pragma once
#include "b15_risk.hpp"
namespace mingju::regional::balance {
// Summary for one active rival and one candidate tile. Only this player's
// own exchanged tiles and discards that were public at the time are used.
using History = std::array<float, 192>;
inline History observations(const View &v, int s, int t) {
    History f{};
    auto x = risk(v, s, t);
    std::copy(x.begin(), x.end(), f.begin());
    int j = 112;
    auto add = [&](float z) { f.at(j++) = z; };
    bool next = s == (v.seat + 1) % 4, prior = v.seat == (s + 1) % 4;
    auto &e = v.exchanged;
    int m = v.lack[s], suit = t / 9;
    int sent = 0, got = 0, otherSent = 0, otherGot = 0;
    for (int k = 0; k < 27; k++) {
        if (k / 9 == suit) {
            sent += e.sent[k];
            got += e.received[k];
        }
        if (k / 9 == m) {
            otherSent += e.sent[k];
            otherGot += e.received[k];
        }
    }
    add(next);
    add(prior);
    add(next * sent / 3.f);
    add(prior * got / 3.f);
    add(next * otherSent / 3.f);
    add(prior * otherGot / 3.f);
    add(next * e.sent[t]);
    add(prior * e.received[t]);
    int known = next ? std::max(0, e.sent[t] - v.exposed[s][t] - v.discarded[s][t]) : 0;
    add(known);
    add(known > 0);
    for (int i = -2; i <= 2; i++)
        if (i) {
            bool ok = t % 9 + i >= 0 && t % 9 + i < 9;
            add(ok && next ? e.sent[t + i] : 0);
            add(ok && prior ? e.received[t + i] : 0);
        }
    int all = 0, free = 0, earlier = 0, recent = 0, duplicates = 0, played = 0, higher = 0, lower = 0;
    int last = -1, jump = 0, same = 0, below = 0, above = 0, older = 0, off = 0, mid = 0;
    int latest[4] = {-1, -1, -1, -1};
    int age[4] = {0, 0, 0, 0};
    int recentT = -1, firstT = -1, otherT = -1;
    for (int i = v.river.size - 1; i >= 0; i--) {
        int k = v.river.tile[i] % 27, a = v.river.tile[i] / 27;
        if (a != s) {
            if (k == t && otherT < 0)
                otherT = free;
            continue;
        }
        ++all;
        if (k / 9 == m)
            continue;
        if (free < 4) {
            latest[free] = k;
            age[free] = v.river.size - i;
        }
        if (k == t) {
            firstT = free;
            if (recentT < 0)
                recentT = free;
        }
        if (last >= 0) {
            jump += last < k;
            duplicates += last == k;
            mid += k % 9 > 1 && k % 9 < 7;
        }
        if (k / 9 == suit) {
            same++;
            below += k < t;
            above += k > t;
            if (free < 4)
                recent++;
            else
                older++;
            if (k > t && free < 4)
                higher++;
            if (k < t && free < 4)
                lower++;
        }
        if (k > t)
            earlier++;
        if (free < 4 && k / 9 != suit)
            off++;
        played += v.discarded[s][k] > 1;
        last = k;
        free++;
    }
    for (int i = 0; i < 4; i++) {
        int k = latest[i];
        add(k < 0);
        add(k >= 0 ? k / 26.f : 0);
        add(k >= 0 && k < t);
        add(k == t);
        add(k > t);
        add(k >= 0 && k / 9 == suit);
        add(k >= 0 && k / 9 == suit && std::abs(k - t) <= 2);
        add(k >= 0 ? std::abs(k % 9 - 4) / 4.f : 0);
        add(k >= 0 ? v.visible[k] / 4.f : 0);
        add(age[i] / 16.f);
    }
    for (float z : {all / 16.f,
                    free / 10.f,
                    earlier / 6.f,
                    recent / 4.f,
                    duplicates / 3.f,
                    played / 4.f,
                    higher / 4.f,
                    lower / 4.f,
                    jump / 6.f,
                    same / 6.f,
                    below / 6.f,
                    above / 6.f,
                    older / 6.f,
                    off / 4.f,
                    mid / 6.f,
                    recentT / 8.f,
                    firstT / 8.f,
                    otherT / 8.f,
                    float(otherT == 0),
                    float(recentT == 0),
                    float(free > 0 && earlier == 0),
                    float(t / 9 == v.lack[v.seat])})
        add(z);
    return f;
}
} // namespace mingju::regional::balance
