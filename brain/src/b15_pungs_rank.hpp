#pragma once
#include "b15_pungs.hpp"
namespace mingju::regional::pungs {
#include "csPungs.inc"
inline bool enabled(const Balance &w) { return w[23] == 751; }
struct Value {
    array<float, 8> y{};
    bool chow = false;
    float bias(const Balance &w) const {
        if (chow)
            return -.01f * w[16] * y[0];
        return .01f * (w[9] * y[0] + w[10] * y[1] + w[11] * y[2] - w[12] * y[3] - w[13] * y[4] +
                       w[14] * y[6] - w[15] * y[7]);
    }
};
inline vector<Value> compare(const View &v, const vector<targets::Move> &list, const vector<int> &ids) {
    vector<Value> values(list.size());
    mates::State state(v);
    for (int id : ids) {
        auto &m = list[id];
        if (m.action == "PENG") {
            auto next = balance::width::postClaim(v, m.action);
            // Future compulsory discards use the original policy. No wall information is used.
            auto answer = balanceAction(next, horizon::parent).action;
            int t = parse(answer.substr(5));
            values[id].y = infer<8>(encode(next, t, mates::State(next)), csPungs);
        } else {
            values[id].chow = m.action.find("CHI ") == 0;
            int t = m.action.find("PLAY ") == 0 ? parse(m.action.substr(5)) : -1;
            values[id].y = infer<8>(encode(v, t, state), csPungs);
        }
    }
    return values;
}
inline float delta(const Value &option, const Value &baseline, const Balance &w) {
    if (option.chow || baseline.chow) {
        if (option.chow && baseline.chow)
            return 0;
        float chance = option.chow ? option.y[0] : baseline.y[0];
        return .01f * w[16] * chance * (baseline.chow ? 1 : -1);
    }
    return option.bias(w) - baseline.bias(w);
}
} // namespace mingju::regional::pungs
