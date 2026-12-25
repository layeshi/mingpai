#pragma once
#include "../lab/replicas/option.hpp"
#include "../lab/continue_win/input.hpp"
namespace mingju::regional::replicas {
#include "csReplicas.inc"
inline bool enabled(const Balance &w) { return w[23] == 814; }
using Raw = array<float, 248>;
inline Raw flatten(const Profile &p) {
    Raw a{};
    std::copy(p.x.begin(), p.x.end(), a.begin());
    for (int j = 0; j < 3; j++)
        std::copy(p.p[j].begin(), p.p[j].end(), a.begin() + 224 + 8 * j);
    return a;
}
inline array<double, 2> scores(const Raw &base, const Raw &alt) {
    array<double, 269> x{};
    int j = 0;
    auto difference = [&](int first, int last, double scale = 1.) {
        for (int k = first; k < last; k++)
            x.at(j++) = scale * (double(alt[k]) - base[k]);
    };
    difference(0, 96);
    difference(192, 200);
    difference(212, 248);
    for (int i = 48; i < 96; i++)
        x.at(j++) = base[i];
    for (int i = 192; i < 248; i++)
        x.at(j++) = base[i];
    x.at(j++) = 1.;
    difference(224, 248, base[200]);
    if (j != 269)
        throw std::logic_error("replicas input size");
    auto value = [&](int k) {
        auto &w = csReplicas[0][k];
        return std::inner_product(x.begin(), x.end(), w, double(w[269]));
    };
    double net = 1.05 * value(0) + .3 * value(1);
    double balance =
        net + 1.5 * value(2) + 4 * value(3) - 6 * value(4) - .6 * value(5) + 1.5 * value(6);
    if (!std::isfinite(net) || !std::isfinite(balance))
        throw std::logic_error("replicas score");
    return {net, balance};
}
inline vector<string> moves(const View &v, const vector<Balance> &arms) {
    auto base = actor::historical(v, 5);
    vector<string> result(arms.size(), base);
    if (v.legal.size() < 2)
        return result;
    if (std::any_of(arms.begin(), arms.end(), [](auto &w) { return w[1] == 1; })) {
        auto prev = balanceAction(v, later::fixed).action;
        for (size_t i = 0; i < arms.size(); i++)
            if (arms[i][1] == 1)
                result[i] = prev;
    }
    if (std::none_of(arms.begin(), arms.end(), [](auto &w) { return w[1] >= 2; }))
        return result;
    Option q(v, base, true);
    if (q.action.empty())
        return result;
    auto scoresForPlay = scores(flatten(q.old), flatten(q.alt));
    for (size_t i = 0; i < arms.size(); i++) {
        int k = arms[i][1];
        if (k >= 2 && scoresForPlay.at(k - 2) > .08)
            result[i] = q.action;
    }
    return result;
}
} // namespace mingju::regional::replicas
