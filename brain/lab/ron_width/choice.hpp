#pragma once
#include "../switching/switch.hpp"
namespace mingju::regional::ron_width {
struct Choice {
    string primary, alternate;
    switching::Input input{};
    bool changed = false;
    explicit Choice(const View &v) {
        primary = switching::policy(v, false);
        if (v.lack[v.seat] >= 0 || v.actor != v.seat || v.legal.size() < 2 || v.fan.total > 0 ||
            primary.find("PLAY ") != 0)
            return;
        waits::State state(v.hand, v.packs);
        auto width = [&](const string &a) {
            int t = parse(a.substr(5));
            state.change(t, -1);
            unsigned bits = state.masks().high;
            state.change(t, 1);
            int n = 0;
            for (; bits; bits &= bits - 1) {
                int k = __builtin_ctz(bits);
                n += 4 - v.hand[k] - v.visible[k];
            }
            return n;
        };
        int current = width(primary);
        if (!current)
            return;
        int best = current;
        float large = 1, total = 1;
        for (auto &a : v.legal) {
            if (a.find("PLAY ") != 0 || a == primary)
                continue;
            int next = width(a);
            if (next <= current || next < best)
                continue;
            auto q = balance::jointPrediction(v, a);
            if (next > best || q[1] < large || (q[1] == large && q[0] < total)) {
                alternate = a;
                best = next;
                large = q[1];
                total = q[0];
            }
        }
        if (alternate.empty())
            return;
        input = switching::encode(v, {primary, alternate});
        if (input[85] * 8 != current || input[341] * 8 != best)
            throw std::logic_error("high wait count");
        changed = true;
    }
};
} // namespace mingju::regional::ron_width
