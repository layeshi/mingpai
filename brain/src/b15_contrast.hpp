#pragma once
// In the balance namespace. Only a single lower-risk alternative is
// nominated. Training and inference use the same nomination process.
inline float exposure(const PolicyFeatures &x) {
    return .80f * x[3] + .22f * x[4] + .45f * x[188] + .55f * x[212] + .12f * x[213];
}
inline PolicyFeatures conditional(const Proposal &o) {
    const auto &x = o.x;
    PolicyFeatures f{};
    int j = 0;
    for (float z :
         {1.f, x[10], x[47], x[211], x[210], std::clamp(3 * x[107], 0.f, 1.f),
          std::clamp(4 * x[188], 0.f, 1.f), float(o.op == "PENG" || o.op == "PASS" || o.op == "HU")})
        for (int k : {0,   1,   2,   3,   4,   5,   6,   7,   8,   9,   37,  47,  48,  106, 107, 110,
                      129, 130, 132, 133, 135, 188, 189, 190, 191, 192, 198, 199, 205, 206, 212, 213})
            f.at(j++) = x[k] * z;
    return f;
}
Contrast protect(const View &v, bool original) {
    auto active = aggressive();
    if (original) {
        active.fill(0);
        active[0] = 4700;
        active[1] = 100;
        active[2] = 70;
        active[3] = 350;
        active[4] = 160;
        active[5] = 4908;
        active[22] = 100;
    }
    if (!branch(v) || v.previousLiability > 0)
        return {balanceAction(v, active).action, {}};
    vector<Proposal> options, scored;
    proposals(v, teacherPolicy(), options);
    auto action = blended(v, options, {active}, &scored).front();
    std::stable_sort(scored.begin(), scored.end(), [](auto &a, auto &b) { return a.x[9] > b.x[9]; });
    if (scored.front().op != action)
        throw std::logic_error("ranking mismatch");
    auto &top = scored.front();
    int other = -1;
    float risk = exposure(top.x), best = -1.e9f;
    vector<string> seen{action};
    for (int i = 1; i < int(scored.size()); i++) {
        auto &o = scored[i];
        if (std::find(seen.begin(), seen.end(), o.op) != seen.end())
            continue;
        seen.push_back(o.op);
        float saved = risk - exposure(o.x);
        float loss = top.x[9] - o.x[9];
        if (saved < .004f || loss > 6 * saved + .10f)
            continue;
        float score = 3 * saved - loss;
        if (score > best) {
            other = i;
            best = score;
        }
    }
    if (other < 0)
        return {action, {}};
    auto a = conditional(top), b = conditional(scored[other]);
    for (size_t i = 0; i < a.size(); i++)
        a[i] -= b[i];
    return {action, scored[other].op, a};
}
