#pragma once
#include "../../src/b15_table.hpp"
#include "../../src/b15_arrival.hpp"
namespace mingju::regional::singles {
struct Options {
    int groups = 0, complete = 0;
    vector<size_t> ids;
    explicit Options(const View &v, const string &action) {
        if (v.actor != v.seat || v.lack[v.seat] >= 0 || v.left[0] <= 0 || v.legal.size() < 2 ||
            action.find("PLAY ") != 0 || v.hand[parse(action.substr(5))] != 1)
            return;
        for (auto &pack : v.packs)
            if (pack.type == 1)
                return;
        groups = complete = v.packs.size();
        for (int t = 0; t < 27; t++) {
            groups += v.hand[t] >= 2;
            complete += v.hand[t] >= 3;
        }
        if (groups < 3)
            return;
        for (size_t i = 0; i < v.legal.size(); i++) {
            auto &op = v.legal[i];
            if (op.find("PLAY ") != 0) {
                ids.clear();
                return;
            }
            if (v.hand[parse(op.substr(5))] == 1)
                ids.push_back(i);
        }
    }
};
using Input = array<float, 256>;
inline vector<Input> choices(const View &v, const Options &o) {
    auto x = actor::Observation(v).choices();
    auto u = tablemodel::encode(v);
    auto z = tablemodel::inferTable(u);
    arrival::Inputs features(v);
    vector<Input> rows(o.ids.size());
    for (size_t i = 0; i < o.ids.size(); i++) {
        size_t k = o.ids[i];
        int t = parse(v.legal[k].substr(5));
        auto &a = rows[i];
        std::copy(x[k].begin(), x[k].end(), a.begin());
        auto m = infer<8>(features.state.encode(v, t), mates::csMates);
        std::copy(m.begin(), m.end(), a.begin() + 224);
        auto risk = balance::jointPrediction(v, v.legal[k]);
        auto event = arrival::predict(features.encode(t, t, risk));
        std::copy(event.begin(), event.end(), a.begin() + 232);
        int j = 240;
        for (int r = 0; r < 3; r++)
            for (int d : {0, 1, 2, 5, 6})
                a.at(j++) = z[r][t][d];
        a.at(j++) = actor::forward(x[k], 785)[0];
        if (j != 256)
            throw std::logic_error("input width");
    }
    return rows;
}
} // namespace mingju::regional::singles
