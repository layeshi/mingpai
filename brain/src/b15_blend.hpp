#pragma once
// Included in the balance namespace, after the Sichuan parameter arrays.
// The same action proposal and public position are used for all mixtures.
#include "scSecond.inc"
#include "continuedDual.inc"
#include "scPlain.inc"
#include "scAdjusted.inc"
#include "scDecisions.inc"
inline vector<string> blended(const View &v, const vector<Proposal> &options,
                              const vector<Balance> &arms, vector<Proposal> *trace = nullptr) {
    vector<float> best(arms.size(), -1.e9f);
    vector<string> moves(arms.size());
    int decision = v.actor == v.seat
                       ? 0
                       : (std::find(v.legal.begin(), v.legal.end(), "HU") != v.legal.end() ? 2 : 1);
    for (auto &o : options) {
        auto &x = o.x;
        array<float, 18> f{};
        for (int i = 0; i < 6; i++) {
            f[i] = std::inner_product(x.begin(), x.end(), scPreference[i], 0.f) - x[8];
            f[6 + i] = std::inner_product(x.begin(), x.end(), scLimits[i], 0.f) - x[8];
        }
        float late = 1 - x[10], strong = std::clamp(x[107] * 3.f, 0.f, 1.f);
        f[12] = x[1];
        f[13] = x[2];
        f[14] = -x[3];
        f[15] = -x[188] * (1 - strong);
        f[16] = (f[4] - f[2]) * strong;
        f[17] = (f[2] - f[0]) * late;
        // Mid-hand baseline is the fourth full-game blend finalist.
        constexpr array<int, 18> baseline{69, 51, 32, 7,  -7, -9, 17, 1,  22,
                                          6,  -8, 4,  12, 57, 54, 6,  26, 53};
        float reference = x[8] + .01f * std::inner_product(f.begin(), f.end(), baseline.begin(), 0.f);
        if (trace) {
            trace->push_back(o);
            trace->back().x[9] = reference;
        }
        float exposed = x[188], dangerous = x[189] + 2 * x[190];
        float activeFraction = x[211], previouslyPaid = x[209], nearingEnd = x[210];
        float winNow = o.op == "HU", claim = o.op == "PENG";
        array<float, 18> factors{x[1],
                                 x[2],
                                 -x[3],
                                 -x[4],
                                 x[5],
                                 x[6],
                                 -(1 - previouslyPaid) * exposed,
                                 -dangerous,
                                 -exposed * late,
                                 x[208] * (.7f + .66f * activeFraction) + .35f * x[207] +
                                     winNow * nearingEnd,
                                 x[5] * nearingEnd,
                                 x[6] * activeFraction,
                                 x[2] * strong,
                                 exposed * strong,
                                 winNow,
                                 claim,
                                 claim * late,
                                 previouslyPaid * (x[0] + .6f * x[5])};
        auto revised = x;
        revised[9] = reference;
        array<float, 8> continuationValue{};
        if (std::any_of(arms.begin(), arms.end(), [](auto &w) { return w[5] == 4507 || w[5] == 4508; }))
            continuationValue = utility<256>(revised, continuedDual);
        array<float, 8> jointRisk{};
        bool offered = o.op.find("PLAY ") == 0;
        if (offered &&
            std::any_of(arms.begin(), arms.end(), [](auto &w) { return w[5] >= 4601 && w[5] <= 4609; }))
            jointRisk = jointPrediction(v, o.op);
        completions::Risk shapeRisk{};
        if (offered &&
            ((trace && arms.front()[5] == 4908) || std::any_of(arms.begin(), arms.end(), [](auto &w) {
                 return w[5] >= 4901 && w[5] <= 4912 && w[21] >= 101 && w[21] <= 109;
             })))
            shapeRisk = completions::predict(v, o.op);
        for (size_t j = 0; j < arms.size(); j++) {
            float value =
                x[8] + .01f * std::inner_product(f.begin(), f.end(), arms[j].begin() + 6, 0.f);
            int mode = arms[j][5] - 4300;
            if (mode >= 601 && mode <= 612) {
                auto features = contextFeatures(revised);
                auto &w = arms[j];
                float tilt = std::inner_product(
                    features.begin(), features.end(),
                    mode <= 606 ? scContext[mode - 601] : scFrontier[mode - 607], 0.f);
                value =
                    reference + .01f * (w[22] * tilt + w[8] * x[1] + w[9] * x[2] - w[10] * x[3] -
                                        w[11] * x[4] - w[16] * x[188] + w[14] * x[6] + w[13] * x[5]);
                if (w[5] == 4908 && w[23] > 0) {
                    int index = decision == 0   ? w[6]
                                : decision == 1 ? w[7]
                                                : (previouslyPaid && w[15] ? w[15] : w[12]);
                    if (index >= 1 && index <= 6) {
                        float adjust = std::inner_product(features.begin(), features.end(),
                                                          scDecisions[index - 1][decision], 0.f);
                        value += .01f * w[23] * adjust;
                    }
                }
                if (offered && w[21] >= 101 && w[21] <= 109)
                    value -= completions::cost(w[21] - 100, shapeRisk, true, exposed, dangerous,
                                               previouslyPaid);
                if (mode >= 607 && w[20]) {
                    // Prevent a large final check payment while defending.
                    float check =
                        x[208] * (.7f + .65f * activeFraction) + .35f * x[207] + winNow * nearingEnd;
                    value += .01f * w[20] * check;
                }
                // A later payment is still charged in full. The hand-level
                // frequency changes only on a first liability.
                if (!previouslyPaid)
                    value -= .01f * (w[17] * exposed + w[18] * x[3]);
                else
                    value += .01f * w[19] * (x[0] + .25f * x[6] - .25f * x[4]);
            } else if (mode >= 401 && mode <= 412) {
                const auto &w = arms[j];
                auto &coef = mode <= 406 ? scPlain[mode - 401] : scAdjusted[mode - 407];
                float estimate = std::inner_product(revised.begin(), revised.end(), coef, 0.f);
                value = reference + .01f * (w[22] * (estimate - reference) + w[8] * x[1] + w[9] * x[2] -
                                            w[10] * x[3] - w[11] * x[4] + w[13] * x[5] + w[14] * x[6] -
                                            w[16] * x[188]);
            } else if (mode >= 301 && mode <= 309) {
                value = reference;
                if (offered)
                    value -= exposureAdjustment(true, mode - 300, jointRisk, x[188],
                                                x[189] + 2 * x[190], x[209], x[107]);
            } else if (mode >= 201 && mode <= 208) {
                const auto &w = arms[j];
                float score = 0;
                if (mode <= 206) {
                    score =
                        std::inner_product(revised.begin(), revised.end(), scSecond[mode - 201], 0.f);
                    score += .01f *
                             (w[8] * x[1] + w[9] * x[2] - w[10] * x[3] - w[11] * x[4] - w[16] * x[188]);
                } else {
                    auto [net, win, high, deal, cost, check, kong, self] = continuationValue;
                    score = net + .01f * (w[8] * win + w[9] * high - w[10] * deal - w[11] * cost +
                                          w[13] * check + w[14] * kong + w[15] * self - w[16] * x[188]);
                    if (mode == 208) {
                        float linear =
                            std::inner_product(revised.begin(), revised.end(), scSecond[0], 0.f);
                        score = .6f * score + .4f * linear;
                    }
                }
                value = reference + .01f * w[22] * (score - reference);
            } else if (mode == 100) {
                value = reference + .01f * std::inner_product(factors.begin(), factors.end(),
                                                              arms[j].begin() + 6, 0.f);
            } else if (mode) {
                // End-of-wall check payments favor a legal wait, including
                // when all copies have been seen. Risk still counts in full.
                float ready = x[208], points = x[207], end = x[210], paid = x[209];
                float active = 3 * x[211], hu = o.op == "HU";
                float protection = ready * (.7f + .22f * active) + points * .35f;
                float settle = protection + hu * end;
                float danger = x[188] + x[189] + 2 * x[190];
                if (mode == 1)
                    value += settle;
                if (mode == 2)
                    value += settle * .45f + end * x[5] * .35f;
                if (mode == 3)
                    value += .75f * settle + paid * (.35f * x[0] + .22f * x[5] + .35f * x[6]);
                if (mode == 4)
                    value += .7f * settle - .8f * (1 - paid) * danger + .20f * x[6];
                if (mode == 5)
                    value += .9f * settle + .16f * x[6] + .24f * x[5] - .30f * danger + .07f * hu;
            }
            if (trace && j == 0 && arms.front()[5] == 4908) {
                auto &row = trace->back().x;
                row[8] = reference;
                row[9] = value;
                row[212] = offered ? shapeRisk.hit : row[188];
                row[213] = offered ? shapeRisk.extra : dangerous;
            }
            if (value > best[j]) {
                best[j] = value;
                moves[j] = o.op;
            }
        }
    }
    return moves;
}

// Use only own hand and visible information, even in the sampler.
Decision continued(const View &v, vector<Proposal> &trace) {
    vector<Proposal> candidates;
    proposals(v, teacherPolicy(), candidates);
    auto chosen = blended(v, candidates, {continuation()}, &trace);
    return {chosen.front(), "按组合策略比较接近的合法选择"};
}
