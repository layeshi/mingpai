#include "shape.hpp"
#include <algorithm>
#include <sstream>
#include <vector>

namespace mingju {
const Shape::Scores& Shape::suit(const int* counts, bool honors) {
    const int n = honors ? 7 : 9;
    int key = 0;
    for (int i = 0; i < n; ++i) key = 5 * key + counts[i];
    // Leading zeroes in a suit must not alias the shorter honors vector.
    key = key * 2 + int(honors);
    auto [entry, inserted] = cache_.try_emplace(key);
    auto& best = entry->second;
    if (!inserted) return best;
    for (auto& row : best) row.fill(-100);
    // Enumerate target triplets and runs in canonical order. Even incomplete
    // groups may retain tiles. A target can never contain a fifth copy.
    int used[9]{};
    auto visit = [&](auto&& self, int start, int groups, int retained) -> void {
        best[groups][0] = std::max(best[groups][0], retained);
        for (int i = 0; i < n; ++i) {
            if (used[i] > 2) continue;
            int gain = std::clamp(counts[i] - used[i], 0, 2);
            if (gain) best[groups][1] = std::max(best[groups][1], retained + gain);
        }
        if (groups == 4) return;
        for (int k = start; k < (honors ? n : n + 7); ++k) {
            int first = k < n ? k : k - n;
            int step = k < n ? 0 : 1;
            int gain = 0;
            bool valid = true;
            for (int p = 0; p < 3; ++p) {
                int i = first + p * step;
                if (++used[i] > 4) valid = false;
                if (used[i] <= counts[i]) ++gain;
            }
            if (valid && gain) self(self, k, groups + 1, retained + gain);
            for (int p = 0; p < 3; ++p) --used[first + p * step];
        }
    };
    visit(visit, 0, 0, 0);
    return best;
}

int Shape::shanten(const Counts& hand) {
    Scores total;
    for (auto& row : total) row.fill(-100);
    total[0][0] = 0;
    for (int offset : {0, 9, 18, 27}) {
        const auto& choices = suit(hand.data() + offset, offset == 27);
        Scores next = total;
        for (int g = 0; g <= 4; ++g)
            for (int p = 0; p <= 1; ++p)
                for (int i = 0; i <= 4 - g; ++i)
                    for (int j = 0; j <= 1 - p; ++j)
                        next[g+i][p+j] = std::max(next[g+i][p+j], total[g][p] + choices[i][j]);
        total = next;
    }
    // Groups retaining no tiles can always be filled with unused kinds.
    int kept = 0;
    for (const auto& row : total) kept = std::max({kept, row[0], row[1]});
    return 13 - kept;
}

std::string Shape::report(const Counts& hand, const Counts& known, bool discard) {
    struct Option { int tile, distance, live; std::string draws; };
    if (discard && shanten(hand) == -1) return "win";
    std::vector<Option> options;
    for (int d = discard ? 0 : -1; d < (discard ? 34 : 0); ++d) {
        Counts after = hand;
        if (d >= 0 && !after[d]) continue;
        if (d >= 0) --after[d];
        const int distance = shanten(after);
        int live = 0;
        std::ostringstream draws;
        for (int t = 0; t < 34; ++t) {
            if (after[t] == 4) continue;
            ++after[t];
            // A non-winning 14-tile hand always has a redundant tile that
            // can be dropped without reducing its maximum retained count.
            if (shanten(after) < distance) {
                const int unseen = 4 - known[t]; // includes the simulated discard
                draws << " " << label(t) << "=" << unseen;
                live += unseen;
            }
            --after[t];
        }
        options.push_back({d, distance, live, draws.str()});
    }
    std::stable_sort(options.begin(), options.end(), [](const auto& a, const auto& b) {
        return a.distance != b.distance ? a.distance < b.distance : a.live > b.live;
    });
    std::ostringstream out;
    for (const auto& o : options) {
        if (o.tile < 0) out << "draw";
        else out << (o.distance == options.front().distance && o.live == options.front().live
                     ? "best " : "also ") << label(o.tile);
        out << " shanten=" << o.distance << " unseen=" << o.live << o.draws << '\n';
    }
    return out.str();
}
}
