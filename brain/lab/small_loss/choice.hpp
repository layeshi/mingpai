#pragma once
#include "../switching/switch.hpp"
namespace mingju::regional::small_loss {
struct Choice {
    string primary, alternate;
    switching::Input input{};
    bool changed = false;
    explicit Choice(const View &v) {
        primary = switching::policy(v, false);
        if (v.actor != v.seat || v.lack[v.seat] >= 0 || v.legal.size() < 2 ||
            (v.phase != "DRAW" && v.phase != "DISCARD"))
            return;
        for (auto &op : v.legal)
            if (op.find("PLAY ") != 0)
                return;
        alternate = switching::policy(v, true);
        if (primary == alternate)
            return;
        auto a = balance::jointPrediction(v, primary), b = balance::jointPrediction(v, alternate);
        if (b[1] > a[1] || std::max(0.f, b[0] - b[1]) + .002f > std::max(0.f, a[0] - a[1]))
            return;
        input = switching::encode(v, {primary, alternate});
        for (int k : {80, 84, 85, 89})
            if (input[k + 256] < input[k])
                return;
        changed = true;
    }
};
} // namespace mingju::regional::small_loss
