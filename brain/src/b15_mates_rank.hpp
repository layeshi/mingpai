#pragma once
#include "b15_mates.hpp"
#include "b15_trace_rank.hpp"
#include "b15_closed.hpp"
#include "b15_pungs_rank.hpp"
namespace mingju::regional::mates {
inline bool enabled(const Balance &w) {
    return w[23] == 691 || w[23] == 698 || trace::enabled(w) || closed::enabled(w) || pungs::enabled(w);
}
inline vector<string> rank(const View &v, const vector<Balance> &arms) {
    bool after = v.phase == "DISCARD" && v.actor == v.seat && v.fan.total < 0;
    auto correct = [](const Balance &w) { return trace::enabled(w) && w[22] == 1; };
    if (v.phase == "START" ||
        (v.fan.total && !(after && std::any_of(arms.begin(), arms.end(), correct))) || v.left[0] <= 0)
        return vector<string>(arms.size(), balanceAction(v, horizon::parent).action);
    auto list = targets::assess(v);
    if (list.empty())
        return vector<string>(arms.size(), b14(v).action);
    auto ids = targets::choices(list);
    const bool early =
        v.packs.empty() && v.left[0] >= 16 && std::any_of(arms.begin(), arms.end(), closed::enabled);
    vector<closed::Opening> opening;
    vector<bool> extra(list.size());
    if (early) {
        for (int i = 0; i < int(list.size()); i++) {
            opening.emplace_back(v, list[i]);
            if (i > 0 && std::find(ids.begin(), ids.end(), i) == ids.end() &&
                list[i].terms[0] >= list.front().terms[0] - .36f) {
                extra[i] = true;
                ids.push_back(i);
            }
        }
    }
    if (ids.empty())
        return vector<string>(arms.size(), list.front().action);
    bool discard =
        v.actor == v.seat && (v.phase == "DRAW" || v.phase == "DISCARD") &&
        std::all_of(v.legal.begin(), v.legal.end(), [](auto &op) { return op.find("PLAY ") == 0; });
    int pairs = v.packs.size();
    for (int t = 0; t < 27; t++)
        pairs += v.hand[t] >= 2;
    for (auto &p : v.packs)
        if (p.type == 1)
            pairs = 0;
    bool use = discard && pairs > 0;
    vector<targets::Row> rows(list.size());
    for (int id : ids) {
        rows[id] = targets::difference(v, list.front(), list[id]);
        rows[id][224] = 1;
    }
    ids.push_back(0);
    vector<int> tile(list.size());
    vector<array<float, 8>> y(list.size());
    if (use) {
        State state(v);
        for (int id : ids) {
            int t = tile[id] = parse(list[id].action.substr(5));
            if (!state.pool.n[t] || v.hand[t] > 2)
                continue;
            y[id] = infer<8>(state.encode(v, t), csMates);
            for (float &q : y[id])
                q = std::clamp(q, 0.f, 1.f);
        }
    }
    vector<trace::Estimates> shifts(list.size());
    if (std::any_of(arms.begin(), arms.end(), trace::enabled))
        for (int id : ids)
            shifts[id] = trace::adjustment(v, list[id].discard);
    bool pungEligible = pairs >= 1 && v.left[0] > 0 && pungs::possible(v) &&
                        std::any_of(arms.begin(), arms.end(), pungs::enabled) &&
                        std::all_of(v.legal.begin(), v.legal.end(), [](auto &op) {
                            return op == "PASS" || balance::width::call(op) || op.find("PLAY ") == 0;
                        });
    vector<pungs::Value> pursuit;
    if (pungEligible)
        pursuit = pungs::compare(v, list, ids);
    vector<string> result;
    vector<float> score(list.size());
    for (auto &w : arms) {
        auto plan = horizon::parent;
        if (after && !correct(w)) {
            result.push_back(list.front().action);
            continue;
        }
        bool adjust = trace::enabled(w);
        bool eyes = w[23] == 698 || adjust;
        if (eyes)
            for (int i = 0; i < 7; i++)
                plan[2 + i] += w[11 + i];
        bool openingPhase = early && closed::enabled(w) && w[22] &&
                            !(w[22] == 2 && v.actor != v.seat) && !(w[22] == 3 && v.actor == v.seat);
        auto omit = [&](int id) { return extra[id] && (!openingPhase || !w[20]); };
        int top = 0;
        auto bonus = [&](int id) {
            if (!eyes || v.actor == v.seat || v.tile < 0 || v.tile % 3 != 1)
                return 0;
            return list[id].action == "PENG" ? w[18] : 0;
        };
        for (int id : ids) {
            if (!id || omit(id))
                continue;
            score[id] = targets::estimateGain(rows[id], plan, v.actor != v.seat);
            if (eyes)
                score[id] += .01f * (bonus(id) - bonus(0));
            if (adjust && !(w[22] == 2 && v.actor != v.seat) && !(w[22] == 3 && v.actor == v.seat))
                score[id] += trace::penalty(w, shifts[0]) - trace::penalty(w, shifts[id]);
            if (openingPhase) {
                float bonus = opening[0].cost(w) - opening[id].cost(w);
                float risk = rows[id][17] + 2 * rows[id][18];
                float scale = std::clamp((v.left[0] - 12) / 24.f, 0.f, 1.f);
                score[id] += .01f * (scale * bonus + w[19] * rows[id][0] - (extra[id] ? w[20] : 0) -
                                     w[21] * risk);
            }
            if (pungEligible && pungs::enabled(w) && w[19] && pairs >= w[20] &&
                !(w[19] == 2 && v.actor != v.seat) && !(w[19] == 3 && v.actor == v.seat) &&
                (!w[21] || v.packs.empty())) {
                float bonus = pungs::delta(pursuit[id], pursuit[0], w);
                float limit = w[17] * .01f;
                score[id] += std::clamp(bonus, -limit, limit) - w[18] * .01f * rows[id][17];
            }
            if (score[id] > score[top])
                top = id;
        }
        int chosen = top;
        int base = tile[top];
        if (use && w[1] && pairs >= w[1] && v.left[0] >= w[8] &&
            (v.hand[base] == 1 || (v.hand[base] == 2 && w[7]))) {
            auto priority = [&](int id) {
                if (!eyes || tile[id] % 3 != 1 || v.visible[tile[id]] + v.hand[tile[id]] >= 4)
                    return 0.f;
                return w[9] + w[10] * y[id][1];
            };
            float best = score[top];
            auto &keep = y[top];
            for (int id : ids) {
                if (id == top || omit(id) || v.hand[tile[id]] != v.hand[base])
                    continue;
                const auto &alt = y[id];
                float risk = std::max(0.f, list[id].terms[17] - list[top].terms[17]);
                if (eyes && w[19] && risk > .001f * w[19])
                    continue;
                float gain = w[2] * (keep[0] - alt[0]) + w[3] * (keep[1] - alt[1]) +
                             w[4] * (keep[7] - alt[7]) + w[5] * (keep[6] - alt[6]) - w[6] * risk;
                if (eyes)
                    gain += priority(top) - priority(id);
                float value = score[id] + .01f * gain;
                if (value > best) {
                    best = value;
                    chosen = id;
                }
            }
        }
        result.push_back(list[chosen].action);
    }
    return result;
}
} // namespace mingju::regional::mates
