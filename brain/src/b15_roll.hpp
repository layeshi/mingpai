#pragma once
#include "b15_changsha.hpp"
namespace mingju::regional::balance {
// Training and inference use the very same feature extraction path.
using Roll = array<float, 160>;
inline Roll routeProfile(const View &v, const Choice &o, const plans::Supply &pool) {
    Roll f{};
    int j = 0;
    auto add = [&](float z) { f.at(j++) = z; };
    auto x = pool.describe(v, o.hand, o.packs);
    auto y = infer<8>(x, csB14After), z = infer<8>(x, csB13After);
    auto &a = o.x;
    auto deep = utility<256>(a, csDual);
    array<float, 8> linear{};
    for (int i = 0; i < 8; i++)
        linear[i] = std::inner_product(a.begin(), a.end(), csLinear[0][i], 0.f);
    float d = 0, big = 0, call = 0, feed = 0;
    if (o.discard >= 0)
        for (int s = 0; s < 4; s++)
            if (s != v.seat) {
                auto t = threat(v, s, o.discard);
                d += t[0];
                big += t[1];
                call += t[3];
                feed += t[4];
            }
    float gain = y[0] + 5 * y[1] + 2 * (y[2] + 5 * y[3]);
    float lead = a[203];
    for (float q : {lead, a[204], styleScore(a, linear, 0), styleScore(a, linear, 1), d, big, call,
                    feed, d * gain, gain, gain - d * (1 + gain) - 5 * big - y[4] - y[5] - 5 * y[6]})
        add(q);
    for (auto &q : {deep, linear, y, z})
        for (float u : q)
            add(u);
    for (int k :
         {0,   1,   3,   6,   7,   8,   11,  12,  16,  18,  21,  24,  27,  29,  35,  36,  37,  38,  39,
          45,  46,  70,  91,  140, 141, 142, 143, 145, 146, 147, 160, 161, 162, 163, 164, 165, 166, 167,
          168, 169, 180, 181, 182, 183, 188, 189, 190, 191, 192, 193, 194, 195, 223, 224, 234, 235})
        add(a[k]);
    for (int k : {122, 123, 125, 126, 127, 129, 130, 132, 133, 136, 137, 138, 139, 143, 144, 150, 151,
                  192, 193, 194, 195, 196, 197, 203, 204, 205, 206, 207, 209, 210, 211, 212, 213})
        add(x[k]);
    for (float r : {a[0], a[37], a[160], a[161]})
        for (float q : {d, big, a[189], a[190], y[0], y[1], a[203]})
            add(q * r);
    return f;
}
} // namespace mingju::regional::balance
