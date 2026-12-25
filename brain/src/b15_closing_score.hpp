#pragma once
// Included after the main scorer. Evaluate the original top plan of each
// possible response, before observing any of the other players' replies.
vector<Proposal> choicesAtEnd(const View &v) {
    vector<Proposal> list, scored, unique;
    proposals(v, teacherPolicy(), list);
    auto selected = blended(v, list, {closingBase()}, &scored).front();
    std::stable_sort(scored.begin(), scored.end(), [](auto &a, auto &b) { return a.x[9] > b.x[9]; });
    if (scored.front().op != selected)
        throw std::logic_error("closing order mismatch");
    int players = 4 - std::count(v.retired.begin(), v.retired.end(), true);
    int gap = 0;
    for (int s = v.actor;;) {
        s = (s + 1) % 4;
        if (!v.retired[s])
            ++gap;
        if (s == v.seat)
            break;
    }
    for (auto &o : scored) {
        if (std::any_of(unique.begin(), unique.end(), [&](auto &p) { return p.op == o.op; }))
            continue;
        int until = o.op == "PASS" ? gap : players;
        int draws = v.left[0] < until ? 0 : 1 + (v.left[0] - until) / players;
        auto &x = o.x;
        PolicyFeatures f{};
        int pos = 0;
        for (float t : {1.f, 1.f / (1.f + draws), float(draws == 0), float(v.left[0] == 0), x[209],
                        x[211], std::clamp(x[107] * 3, 0.f, 1.f), float(v.actor != v.seat)})
            for (int k :
                 {0,   1,   2,   3,   4,   5,   6,   7,   8,   9,   47,  48,  106, 107, 110, 132,
                  133, 134, 135, 188, 189, 190, 191, 203, 204, 205, 206, 207, 208, 212, 213, 210})
                f.at(pos++) = t * x[k];
        unique.push_back({o.op, f, o.discard});
    }
    return unique;
}
