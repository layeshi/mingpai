#include "attack.hpp"
#include "practice.hpp"
#include "regional.hpp"
#include <algorithm>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <type_traits>

using namespace mingju;
using namespace mingju::mcr;
namespace {
struct Outcome {
    Seats score{}, win{}, loss{};
    long long peak = 0;
};
template <class T> Outcome game(T table, int candidate, int neural, const vector<Network> &nets, bool defend) {
    constexpr bool standard = std::is_same_v<T, mcr::Table>;
    Outcome result;
    for (int i = 0; !table.done(); ++i) {
        if (i >= 350) throw std::logic_error("unfinished");
        Replies replies;
        for (int seat = 0; seat < 4; seat++) {
            auto v = table.view(seat);
            int missing = -1;
            if constexpr (!standard) missing = table.lack(seat);
            if (seat == candidate) {
                auto start = Clock::now();
                replies[seat] = attack(v, standard, missing, defend).action;
                auto us =
                    std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - start).count();
                result.peak = std::max<long long>(result.peak, us);
            } else if (seat == neural && v.legal.size() > 1) {
                replies[seat] = predict(v, nets).action;
            } else if constexpr (standard)
                replies[seat] = decide(v, 2, 0).action;
            else
                replies[seat] = regional::choose(v, missing).action;
        }
        table.advance(replies);
    }
    if constexpr (standard) {
        const auto &r = table.result();
        result.score = r.scores;
        if (r.winner >= 0) result.win[r.winner] = 1;
        if (r.payer >= 0) result.loss[r.payer] = 1;
    } else {
        result.score = table.scores();
        // Changsha resolves simultaneous declarations by proximity.
        for (auto &p : table.transfers()) {
            if (p.reason == "HU" || p.reason == "ROB" || p.reason == "SELF") {
                result.win[p.to] = 1;
                if (p.reason != "SELF") result.loss[p.from] = 1;
            }
        }
    }
    if (std::accumulate(result.score.begin(), result.score.end(), 0)) throw std::logic_error("score");
    return result;
}
} // namespace
int main(int argc, char **argv) {
    if (argc != 4 && argc != 5) return 2;
    string rule = argv[1];
    if (rule != "mcr" && rule != "cs" && rule != "sc") return 2;
    vector<Network> nets;
    bool compare = argc == 5 && string(argv[4]) == "--defense";
    if (argc == 5 && !compare) {
        if (rule != "mcr") return 2;
        nets.emplace_back(argv[4]);
    }
    int first = std::stoi(argv[2]), count = std::stoi(argv[3]);
    for (int i = 0; i < count; i++) {
        int seed = first + i;
        auto wall = shuffleWall(rule == "mcr" ? 136 : 108, seed);
        auto run = [&](int seat, int neural, bool defend = false) {
            return rule == "mcr" ? game(mcr::Table(wall, seed % 4), seat, neural, nets, defend)
                                 : game(regional::Table(rule == "sc", wall), seat, -1, nets, defend);
        };
        Outcome b;
        if (!compare && nets.empty()) b = run(-1, -1);
        for (int s = 0; s < 4; s++) {
            int neural = nets.empty() ? -1 : (s + 1) % 4;
            if (neural >= 0) b = run(-1, neural);
            if (compare) b = run(s, -1);
            auto a = run(s, neural, compare);
            std::cout << seed << '\t' << s << '\t' << b.score[s] << '\t' << a.score[s] << '\t'
                      << b.win[s] << '\t' << a.win[s] << '\t' << b.loss[s] << '\t' << a.loss[s] << '\t'
                      << a.peak << '\n';
        }
    }
}
