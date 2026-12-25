#pragma once
#include "../lab/compound/inputs.hpp"
#include "../lab/continue_win/input.hpp"
namespace mingju::regional::compound {
#include "csCompound.inc"
inline bool enabled(const Balance &w) { return w[23] == 813; }
inline actor::Events estimate(const Input &x) {
    auto z = balance::utility<256>(x, csCompound);
    float top = std::max(0.f, *std::max_element(z.begin(), z.end()));
    float sum = std::exp(-top);
    for (auto &t : z) {
        t = std::exp(t - top);
        sum += t;
    }
    for (auto &t : z)
        t /= sum;
    return z;
}
struct Plan {
    string reply, discard;
    double value = -1.e30;
};
inline vector<Plan> plans(const View &v, const vector<Balance> &arms) {
    auto old = actor::historical(v, 5);
    auto prior = std::any_of(arms.begin(), arms.end(), [](auto &w) { return w[1] == 1; })
                     ? balanceAction(v, later::fixed).action
                     : old;
    vector<Plan> out(arms.size());
    for (size_t j = 0; j < arms.size(); j++)
        out[j].reply = arms[j][1] == 1 ? prior : old;
    bool discard = v.actor == v.seat && v.phase == "DISCARD";
    if (!discard && !eligible(v))
        return out;
    if (std::none_of(arms.begin(), arms.end(), [](auto &w) { return w[1] >= 2; }))
        return out;
    auto compare = [&](const Input &x, const string &response, const string &play) {
        auto p = estimate(x);
        double net =
            p[0] + 6. * p[1] + 3. * p[2] + 18. * p[3] - p[4] - 6. * p[5] - p[6] - 6. * p[7];
        double win = p[0] + p[1] + p[2] + p[3], big = p[1] + p[3], loss = p[4] + p[5],
               cost = p[4] + 6. * p[5];
        for (size_t j = 0; j < arms.size(); j++) {
            int k = arms[j][1];
            if (k < 2)
                continue;
            double score = net + .04 * x[255] + .10 * (!discard && response == old);
            if (k == 2)
                score += win + 2.8 * big - 4 * loss - .4 * cost + p[3];
            else if (k == 3)
                score += 1.5 * win + 5 * big - 5 * loss - .6 * cost + p[2] + 3. * p[3];
            else
                throw std::logic_error("unknown call model");
            if (!std::isfinite(score))
                throw std::logic_error("nonfinite call");
            if (score > out[j].value)
                out[j] = {discard ? play : response, play, score};
        }
    };
    if (discard) {
        auto rows = after(v);
        for (size_t i = 0; i < rows.size(); i++)
            compare(rows[i], "", v.legal[i]);
    } else
        for (auto &a : v.legal) {
            if (a == "PASS")
                compare(pass(v), a, "");
            else {
                auto post = balance::width::postClaim(v, a);
                auto rows = after(post);
                for (size_t i = 0; i < rows.size(); i++)
                    compare(rows[i], a, post.legal[i]);
            }
        }
    return out;
}
inline vector<string> moves(const View &v, const vector<Balance> &arms) {
    if (v.legal.size() == 1)
        return vector<string>(arms.size(), v.legal.front());
    vector<string> result;
    for (auto &p : plans(v, arms))
        result.push_back(p.reply);
    return result;
}
} // namespace mingju::regional::compound
