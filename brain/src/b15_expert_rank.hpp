#pragma once
#include "b15_experts.hpp"
#include "b15_results.hpp"
#include "b15_joint_score.hpp"
#include "b15_shape_rank.hpp"

namespace mingju::regional::balance::experts {
#include "csExperts.inc"
#include "csTemporal.inc"
#include "csControl.inc"
#include "csBenefit.inc"
#include "csResponses.inc"
#include "csSelective.inc"
inline Input contextualValue(const Input &x, const array<float, 8> &y) {
    array<float, 32> terms{};
    std::copy(y.begin(), y.end(), terms.begin());
    int j = 8;
    for (int k :
         {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 27, 28, 29, 30, 31, 59, 73, 74, 88, 89, 160, 161, 165})
        terms.at(j++) = x[k];
    Input f{};
    j = 0;
    for (float a : {1.f, x[43], x[59], x[27], std::clamp(4 * x[28], 0.f, 1.f),
                    std::clamp(8 * x[4], 0.f, 1.f), x[88], x[89]})
        for (float z : terms)
            f.at(j++) = z * a;
    return f;
}
inline float responseValue(const Input &x, const array<float, 8> &q, int which, int call) {
    array<float, 64> f{};
    std::copy(q.begin(), q.end(), f.begin());
    int j = 8;
    for (int i : {0,  1,  2,  3,  4,  5,  6,  7,   8,   9,   10,  11,  12,  13,  14,  15,  16,  17, 18,
                  19, 20, 21, 22, 23, 24, 25, 26,  27,  28,  29,  30,  31,  32,  33,  34,  73,  74, 75,
                  76, 83, 84, 88, 89, 95, 96, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170})
        f.at(j++) = x[i];
    return std::inner_product(f.begin(), f.end(), csResponses[which - 1][call], 0.f);
}
inline bool enabled(const Balance &w) {
    return w[23] == 541 || (w[23] >= 431 && w[23] <= 433) || w[23] == 441 ||
           (w[23] >= 451 && w[23] <= 456) || w[23] == 461 || w[23] == 462 ||
           (w[23] >= 471 && w[23] <= 476) || (w[23] >= 481 && w[23] <= 486);
}
inline vector<string> rank(const View &v, const vector<Balance> &arms, Input *record = nullptr,
                           vector<Input> *selected = nullptr) {
    auto list = options(v);
    if (list.empty())
        return vector<string>(arms.size(), b14(v).action);
    // Keep the original teacher options first. Only the separate wide
    // classifier experiment uses the remainder of the legal shortlist.
    vector<int> ids;
    for (int k : {161, 0, 160, 162, 163, 164, 165}) {
        int idx = pick(list, k);
        if (std::find(ids.begin(), ids.end(), idx) == ids.end())
            ids.push_back(idx);
    }
    bool call =
        std::any_of(ids.begin(), ids.end(), [&](int i) { return list[i].x[88] || list[i].x[89]; });
    // Gate on the best available high-hand estimate at this position.
    // All choices share the same weights, including a change of route.
    float opportunity = 0;
    for (int id : ids)
        opportunity = std::max(opportunity, .5f * (list[id].x[28] + list[id].x[74]));
    auto narrow = ids.size();
    bool wide = std::any_of(arms.begin(), arms.end(), [](auto &w) { return w[23] == 462; });
    bool results = wide || std::any_of(arms.begin(), arms.end(), [](auto &w) { return w[23] == 461; });
    if (wide)
        for (int i = 0; i < int(list.size()); ++i)
            if (std::find(ids.begin(), ids.end(), i) == ids.end())
                ids.push_back(i);
    vector<float> best(arms.size(), -1.e9f);
    vector<string> result(arms.size());
    for (size_t kopt = 0; kopt < ids.size(); kopt++) {
        auto &o = list[ids[kopt]];
        array<float, 8> jointRisk{};
        bool offered = o.action.find("PLAY ") == 0;
        if (offered && std::any_of(arms.begin(), arms.end(), [](auto &w) {
                return w[23] != 541 && w[17] >= 501 && w[17] <= 509;
            }))
            jointRisk = jointPrediction(v, o.action);
        completions::Risk shapeRisk{};
        if (offered && std::any_of(arms.begin(), arms.end(), [](auto &w) {
                return w[23] != 541 && w[17] >= 521 && w[17] <= 529;
            }))
            shapeRisk = completions::predict(v, o.action);
        Distribution pred{};
        if (results)
            pred = forecastResult(o.x);
        array<float, 22> f{};
        if (std::any_of(arms.begin(), arms.end(), [](auto &w) { return w[23] == 441; })) {
            auto &x = o.x;
            for (int k = 0; k < 3; k++) {
                array<float, 8> q{};
                for (int i = 0; i < 8; i++)
                    q[i] = std::inner_product(x.begin(), x.end(), csExperts[k][i], 0.f);
                float u = q[0] + .55f * q[1] + 1.8f * q[2] - 2.2f * q[3] - .15f * q[4];
                f[k] = u - x[161];
                f[3] += q[1] / 3;
                f[4] += q[2] / 3;
                f[5] -= q[3] / 3;
                f[6] -= q[4] / 3;
                f[7] += q[6] / 3;
            }
            for (int k = 0; k < 6; k++)
                f[8 + k] = x[160 + k] - x[161];
            f[14] = x[0] - x[161];
            f[15] = -x[4];
            f[16] = -x[5];
            f[17] = x[73];
            f[18] = x[74];
            f[19] = x[88];
            f[20] = x[89];
            f[21] = (x[165] - x[161]) * std::clamp(4 * x[74], 0.f, 1.f);
        }
        for (size_t j = 0; j < arms.size(); j++) {
            auto &w = arms[j];
            if (kopt >= narrow && w[23] != 462)
                continue;
            float value = o.x[161];
            if (w[23] == 541) {
                array<float, 8> y{};
                for (int i = 0; i < 8; i++)
                    y[i] = std::inner_product(o.x.begin(), o.x.end(), csExperts[0][i], 0.f);
                auto score = [&](int k) {
                    return y[0] +
                           .01f * (w[k] * y[1] + w[k + 1] * y[2] - w[k + 2] * y[3] - w[k + 3] * y[4] +
                                   w[k + 4] * y[5] + w[k + 5] * y[6] - w[k + 6] * y[7]);
                };
                float weak = std::clamp((.105f - opportunity) / .085f, 0.f, 1.f);
                float strong = std::clamp((opportunity - .145f) / .20f, 0.f, 1.f);
                float mid = score(9);
                float u = mid + weak * (score(2) - mid) + strong * (score(16) - mid);
                value += w[1] * .01f * (u - value);
            } else if (w[23] == 441) {
                value += .01f * std::inner_product(f.begin(), f.end(), w.begin() + 1, 0.f);
            } else if (w[23] == 461 || w[23] == 462 || (w[23] >= 451 && w[23] <= 456)) {
                array<float, 8> before{}, after{};
                for (int i = 0; i < 8; i++) {
                    before[i] = std::inner_product(o.x.begin(), o.x.end(), csExperts[0][i], 0.f);
                    if (w[23] <= 456)
                        after[i] =
                            std::inner_product(o.x.begin(), o.x.end(), csTemporal[w[23] - 451][i], 0.f);
                }
                float u = before[0] +
                          .01f * (55 * before[1] + 180 * before[2] - 220 * before[3] - 15 * before[4]);
                float anchor = value + .01f * (100 * (u - value));
                float estimate = w[23] >= 461 ? expectation(pred, w)
                                              : after[0] + .01f * (w[2] * after[1] + w[3] * after[2] -
                                                                   w[4] * after[3] - w[5] * after[4] +
                                                                   w[6] * after[5] + w[7] * after[6] -
                                                                   w[8] * after[7]);
                value = anchor +
                        .01f * (w[1] * (estimate - anchor) + w[9] * o.x[73] + w[10] * o.x[74] -
                                w[11] * o.x[4] - w[12] * o.x[5] + w[15] * o.x[89] + w[16] * o.x[88]);
            } else if (w[23] >= 481 && w[23] <= 486) {
                const auto &x = o.x;
                float direct = std::inner_product(x.begin(), x.end(), csBenefit[w[23] - 481], 0.f);
                array<float, 8> y{};
                for (int i = 0; i < 8; i++)
                    y[i] = std::inner_product(x.begin(), x.end(), csExperts[0][i], 0.f);
                float u = y[0] + .01f * (55 * y[1] + 180 * y[2] - 220 * y[3] - 15 * y[4]);
                float teacher = value + .01f * (100 * (u - value));
                value = teacher + .01f * (w[1] * (direct - teacher) + w[9] * x[73] + w[10] * x[74] -
                                          w[11] * x[4] - w[12] * x[5] + w[15] * x[89] + w[16] * x[88]);
            } else if (w[1]) {
                array<float, 8> y{};
                for (int i = 0; i < 8; i++)
                    y[i] = std::inner_product(
                        o.x.begin(), o.x.end(),
                        (w[23] >= 471 ? csControl[w[23] - 471][i] : csExperts[w[23] - 431][i]), 0.f);
                auto [net, win, high, loss, cost, self, large, other] = y;
                float u = net + .01f * (w[2] * win + w[3] * high - w[4] * loss - w[5] * cost +
                                        w[6] * self + w[7] * large - w[8] * other);
                value += w[1] * .01f * (u - value);
                if (w[23] == 431 && w[21] >= 1 && w[21] <= 6) {
                    auto z = contextualValue(o.x, y);
                    value += .01f * w[22] *
                             std::inner_product(z.begin(), z.end(), csSelective[w[21] - 1], 0.f);
                }
                if (w[23] == 431 && w[20] > 0) {
                    int k = w[call ? 19 : 18];
                    if (k >= 1 && k <= 6)
                        value += .01f * w[20] * responseValue(o.x, y, k, call);
                }
            }
            if (offered && w[23] != 541 && w[17] >= 521 && w[17] <= 529)
                value -= completions::cost(w[17] - 520, shapeRisk, false, o.x[4], 5 * o.x[5], false);
            if (offered && w[23] != 541 && w[17] >= 501 && w[17] <= 509)
                value -=
                    exposureAdjustment(false, w[17] - 500, jointRisk, o.x[4], 5 * o.x[5], 0, o.x[74]);
            if (value > best[j]) {
                best[j] = value;
                result[j] = o.action;
                if (selected)
                    selected->at(j) = o.x;
                if (record && j == 0)
                    *record = o.x;
            }
        }
    }
    return result;
}
} // namespace mingju::regional::balance::experts
