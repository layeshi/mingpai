#pragma once
#include "b15_roll.hpp"
#include <stdexcept>

namespace mingju::regional::balance::experts {
#include "csPreference.inc"
using Input = array<float, 256>;
struct Option {
    string action;
    Input x;
    int discard = -1;
};
// Preserve one best proposed follow-up per response and expert. At play
// time the discard is chosen anew when the call actually succeeds.
inline vector<Option> options(const View &v, int width = 6, int estimator = 0) {
    auto choices = shortlist(v, width, 0, estimator);
    if (choices.empty())
        return {};
    plans::Supply pool(v);
    vector<Option> list;
    for (auto &o : choices) {
        auto row = routeProfile(v, o, pool);
        auto &a = o.x;
        Input x{};
        std::copy(row.begin(), row.end(), x.begin());
        int j = 160;
        auto add = [&](float f) { x.at(j++) = f; };
        for (auto &policy : csPreference) {
            float q = std::inner_product(row.begin(), row.end(), policy, 0.f);
            add(o.prior + .01f * (100 * (q - o.prior)));
        }
        for (int k : {148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 109, 115, 116, 117, 119,
                      120, 121, 122, 123, 124, 125, 126, 127, 129, 130, 131, 134, 135, 136, 137})
            add(a[k]);
        for (float m : {a[0], a[37], a[161], a[160], a[21], a[15]})
            for (float z : {x[161] - x[0], x[165] - x[0], x[4], x[5], a[139], a[141], a[145], a[27],
                            a[190], a[189]})
                add(z * m);
        if (j != 256)
            throw std::logic_error("bad expert input");
        list.push_back({o.action, x, o.discard});
    }
    return list;
}
inline int pick(const vector<Option> &options, int column) {
    int best = 0;
    for (int i = 1; i < int(options.size()); ++i)
        if (options[i].x[column] > options[best].x[column])
            best = i;
    return best;
}
inline string play(const View &v) {
    if (v.legal.size() == 1)
        return v.legal.front();
    auto list = options(v);
    if (list.empty())
        return b14(v).action;
    return list[pick(list, 161)].action;
}
} // namespace mingju::regional::balance::experts
