#pragma once
// Included in the balance namespace after the original rankings.
namespace width {
inline bool enabled(const Balance &w, bool sc) { return sc ? w[5] == 4800 : w[23] == 491; }
struct Estimate {
    string action;
    int discard;
    float value;
    float risk;
    float high;
};
inline int limit(const Balance &w, bool sc) { return std::clamp(w[sc ? 6 : 0], 1, 12); }
inline vector<string> select(const View &v, const vector<Balance> &arms, int *assumed = nullptr) {
    if (v.legal.size() == 1)
        return vector<string>(arms.size(), v.legal.front());
    bool sc = v.lack[v.seat] >= 0;
    int n = 1;
    bool verify = false;
    for (auto &w : arms) {
        n = std::max(n, limit(w, sc));
        verify |= w[20] != 0;
    }
    vector<Estimate> estimates;
    vector<experts::Option> cs;
    if (sc) {
        if (!branch(v))
            return vector<string>(arms.size(), b14(v).action);
        auto policy = teacherPolicy();
        policy[6] = n;
        vector<Proposal> options, scored;
        proposals(v, policy, options);
        blended(v, options, {continuation()}, &scored);
        for (auto &o : scored)
            estimates.push_back({o.op, o.discard, o.x[9], o.x[188], o.x[2]});
    } else {
        cs = experts::options(v, n, arms.front()[21]);
        if (cs.empty())
            return vector<string>(arms.size(), b14(v).action);
        for (auto &o : cs) {
            array<float, 8> y{};
            for (int i = 0; i < 8; i++)
                y[i] = std::inner_product(o.x.begin(), o.x.end(), experts::csExperts[0][i], 0.f);
            float u = y[0] + .01f * (55 * y[1] + 180 * y[2] - 220 * y[3] - 15 * y[4]);
            float value = o.x[161] + .01f * (100 * (u - o.x[161]));
            estimates.push_back({o.action, o.discard, value, o.x[4], o.x[74]});
        }
    }
    // Evaluate at most one conditional position per distinct response.
    vector<std::pair<string, vector<string>>> follow;
    if (verify)
        for (auto &o : estimates)
            if (call(o.action)) {
                auto it = std::find_if(follow.begin(), follow.end(),
                                       [&](auto &p) { return p.first == o.action; });
                if (it == follow.end())
                    follow.emplace_back(o.action, select(postClaim(v, o.action), arms));
            }
    vector<string> moves;
    for (size_t i = 0; i < arms.size(); i++) {
        auto &w = arms[i];
        auto keep = [&](int id) {
            auto &a = estimates[id].action;
            return id < limit(w, sc) || a == "PASS" || a == "HU";
        };
        vector<int> order;
        if (!sc) {
            for (int k : {161, 0, 160, 162, 163, 164, 165}) {
                int first = 0;
                for (int j = 1; j < int(cs.size()); j++)
                    if (keep(j) && cs[j].x[k] > cs[first].x[k])
                        first = j;
                if (std::find(order.begin(), order.end(), first) == order.end())
                    order.push_back(first);
            }
        }
        int supported = order.size();
        if (sc || w[19])
            for (int j = 0; j < int(estimates.size()); j++)
                if (keep(j) && std::find(order.begin(), order.end(), j) == order.end())
                    order.push_back(j);
        float best = -1.e9f;
        string selected;
        for (size_t j = 0; j < order.size(); j++) {
            auto &e = estimates[order[j]];
            float value = e.value + .01f * (w[10] * e.high - w[11] * e.risk);
            if (!sc && int(j) >= supported)
                value -= .01f * w[18];
            if (w[20] && call(e.action)) {
                for (auto &p : follow)
                    if (p.first == e.action && p.second[i] != "PLAY " + code(e.discard))
                        value -= .01f * w[20];
            }
            if (value > best) {
                best = value;
                selected = e.action;
                if (assumed && i == 0)
                    *assumed = e.discard;
            }
        }
        if (selected.empty())
            throw std::logic_error("no ranked choice");
        moves.push_back(selected);
    }
    return moves;
}
string planned(const View &v, int &discard) {
    bool sc = v.lack[v.seat] >= 0;
    Balance w{};
    w[sc ? 6 : 0] = sc ? 5 : 6;
    w[sc ? 5 : 23] = sc ? 4800 : 491;
    discard = -1;
    return select(v, {w}, &discard).front();
}
} // namespace width
