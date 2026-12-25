#pragma once
#include "b15_gift.hpp"
namespace mingju::regional::gift {
using Declaration = array<float, 256>;
// The other three players declare simultaneously. No rival declaration or
// response is a feature of this decision.
inline Declaration declaration(const View &v, const string &action) {
    if (v.phase != "LACK")
        throw std::invalid_argument("expected declaration");
    auto encoded = exchange::encode(v, action);
    auto q = balance::utility<176>(encoded, lackDual);
    Declaration z{};
    std::copy(encoded.begin(), encoded.end(), z.begin());
    int j = 176;
    auto add = [&](float x) { z.at(j++) = x; };
    for (float x : q)
        add(x);
    float prior = score(v, action);
    add(prior);
    int m = string("WBT").find(action[5]);
    for (int i = 0; i < 3; i++) {
        int s = (m + i) % 3;
        int n = 0, given = 0, got = 0, unseen = 0, dead = 0, links = 0, pairs = 0, triples = 0,
            singles = 0;
        float center = 0, blocked = 0;
        for (int k = 9 * s; k < 9 * s + 9; k++) {
            int h = v.hand[k], a = v.exchanged.sent[k], b = v.exchanged.received[k];
            n += h;
            given += a;
            got += b;
            unseen += 4 - h - a;
            dead += h > 0 && h + a == 4;
            pairs += h == 2;
            triples += h >= 3;
            singles += h == 1;
            center += h * (4 - std::abs(k % 9 - 4));
            blocked += h * a;
            for (int r = -2; r <= 2; r++) {
                int t = k + r;
                if (r && t >= 0 && t / 9 == s)
                    links += h * v.exchanged.sent[t] * (3 - std::abs(r));
            }
        }
        fit::Suit shapes = fit::shapes([&]() {
            int key = 0;
            for (int k = 0; k < 9; k++)
                key += v.hand[s * 9 + k] * fit::power[k];
            return key;
        }());
        float close = n - shapes.fit[3][fit::Any].held;
        float improve = 0;
        for (unsigned bits = shapes.fit[4][fit::Any].improve; bits; bits &= bits - 1) {
            int t = 9 * s + __builtin_ctz(bits);
            improve += 4 - v.hand[t] - v.exchanged.sent[t];
        }
        for (float f :
             {n / 10.f, given / 3.f, got / 3.f, unseen / 36.f, dead / 3.f, links / 12.f, pairs / 4.f,
              triples / 3.f, singles / 7.f, center / 32.f, blocked / 6.f, close / 6.f, improve / 24.f})
            add(f);
    }
    for (float f : {z[185], z[186], z[187], z[40]})
        for (float t : q)
            add(f * t);
    if (j != 256)
        throw std::logic_error("bad declaration width");
    return z;
}
} // namespace mingju::regional::gift
