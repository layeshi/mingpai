#pragma once
#include "b15_pursuit.hpp"
namespace mingju::regional::balance::diverse {
struct Plan {
    string action;
    experts::Input x;
    float value;
    bool known;
    int discard;
};
inline vector<Plan> nominations(const View &v) {
    const auto &w = pursuit::regular;
    auto list = experts::options(v);
    if (list.empty())
        return {};
    vector<int> ids;
    float opportunity = 0;
    for (int k : {161, 0, 160, 162, 163, 164, 165}) {
        int id = experts::pick(list, k);
        if (std::find(ids.begin(), ids.end(), id) == ids.end())
            ids.push_back(id);
        opportunity = std::max(opportunity, .5f * (list[id].x[28] + list[id].x[74]));
    }
    size_t narrow = ids.size();
    for (int i = 0; i < int(list.size()); i++)
        if (std::find(ids.begin(), ids.end(), i) == ids.end())
            ids.push_back(i);
    vector<Plan> plans;
    for (size_t j = 0; j < ids.size(); j++) {
        auto &o = list[ids[j]];
        auto &x = o.x;
        array<float, 8> y{};
        for (int i = 0; i < 8; i++)
            y[i] = std::inner_product(x.begin(), x.end(), experts::csExperts[0][i], 0.f);
        auto score = [&](int k) {
            return y[0] + .01f * (w[k] * y[1] + w[k + 1] * y[2] - w[k + 2] * y[3] - w[k + 3] * y[4] +
                                  w[k + 4] * y[5] + w[k + 5] * y[6] - w[k + 6] * y[7]);
        };
        float weak = std::clamp((.105f - opportunity) / .085f, 0.f, 1.f);
        float strong = std::clamp((opportunity - .145f) / .20f, 0.f, 1.f);
        float mid = score(9);
        float u = mid + weak * (score(2) - mid) + strong * (score(16) - mid);
        float value = x[161] + w[1] * .01f * (u - x[161]);
        plans.push_back({o.action, x, value, j < narrow, o.discard});
    }
    std::stable_sort(plans.begin(), plans.end(),
                     [](auto &a, auto &b) { return a.known != b.known ? a.known : a.value > b.value; });
    vector<Plan> result;
    for (auto &p : plans) {
        if (std::none_of(result.begin(), result.end(), [&](auto &r) { return p.action == r.action; }))
            result.push_back(p);
    }
    return result;
}
} // namespace mingju::regional::balance::diverse
