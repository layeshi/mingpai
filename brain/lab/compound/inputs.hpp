#pragma once
#include "../actor/returns.hpp"
#include "../../src/b15_transition.hpp"
namespace mingju::regional::compound {
using Input = array<float, 256>;
inline bool eligible(const View &v) {
    if (v.lack[v.seat] >= 0 || v.phase != "PLAY" || v.actor == v.seat || v.legal.size() < 2 ||
        v.fan.total > 0)
        return false;
    return std::all_of(v.legal.begin(), v.legal.end(),
                       [](auto &a) { return a == "PASS" || balance::width::call(a); });
}
inline Input encode(const actor::Features &x, int kind, bool preferred) {
    Input row{};
    std::copy(x.begin(), x.end(), row.begin());
    int j = 224;
    for (int version : {794, 805, 810})
        for (float z : transition::estimate(x, version))
            row.at(j++) = z;
    auto p = actor::forward(x, 785);
    for (float q : {p[0], p[1], p[2], p[3], float(kind == 0), float(kind == 1), float(kind == 2),
                    float(preferred)})
        row.at(j++) = q;
    return row;
}
inline vector<Input> after(const View &v) {
    if (v.phase != "DISCARD" || v.actor != v.seat || v.packs.empty())
        throw std::logic_error("expected mandatory discard");
    int kind = v.packs.back().type;
    if (kind != 1 && kind != 2)
        throw std::logic_error("not chow or pung");
    auto base = actor::historical(v, 5);
    auto x = actor::Observation(v).choices(true);
    vector<Input> rows;
    for (size_t i = 0; i < x.size(); i++)
        rows.push_back(encode(x[i], kind, v.legal[i] == base));
    return rows;
}
inline Input pass(const View &v) {
    auto x = actor::Observation(v).choices();
    return encode(x.at(actor::indexOf(v, "PASS")), 0, true);
}
} // namespace mingju::regional::compound
