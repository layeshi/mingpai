#include "../continue_win/input.hpp"
#include "../actor/returns.hpp"
#include "../futures/reshuffle.hpp"
#include "practice.hpp"
#include <chrono>
#include <fstream>
using namespace mingju;
using namespace mingju::regional;
namespace {
using Game = regional::Table;
using Clock = std::chrono::steady_clock;
struct Row {
    actor::Features x;
    array<float, 16> meta;
    array<actor::Events, 4> target;
    actor::Events y;
};
static_assert(sizeof(Row) == 280 * sizeof(float));
Replies act(const Game &g, const Seats &policy) {
    Replies r;
    for (int s = 0; s < 4; s++) {
        auto v = g.view(s);
        auto start = Clock::now();
        r[s] = v.legal.size() == 1 ? v.legal.front()
               : policy[s] == 6    ? balanceAction(v, later::fixed).action
                                   : actor::historical(v, policy[s]);
        if (Clock::now() - start >= std::chrono::milliseconds(500))
            throw std::runtime_error("action timeout");
    }
    return r;
}
void follow(Game h, Replies replies, const Seats &policy, int seat, int k, bool finish, Row &row) {
    h.advance(replies);
    bool valued = false;
    while (!h.done()) {
        auto v = h.view(seat);
        replies = act(h, policy);
        if (!valued && v.legal.size() > 1) {
            auto id = actor::indexOf(v, replies[seat]);
            row.target[k] = transition::estimate(actor::Observation(v).choices().at(id), 794);
            valued = true;
            if (!finish)
                return;
        }
        h.advance(replies);
    }
    auto y = actor::classify(h, seat);
    if (!valued) {
        row.target[k] = y;
        row.meta[11 + k] = 1;
    }
    if (finish) {
        row.y = y;
        row.meta[15] = h.scores()[seat];
    }
}
void record(int seed, std::ofstream &out) {
    bool check = seed < 154660000 || seed >= 154721440;
    std::mt19937 gen(seed + 167751);
    int seat = seed % 4, target = gen() % 16, step = 0;
    Seats policy{};
    policy[seat] = 6;
    if (gen() % 10 >= 7) {
        constexpr int pool[] = {2, 3, 5, 6};
        int rival = (seat + 1 + gen() % 3) % 4;
        policy[rival] = pool[gen() % 4];
    }
    auto wall = shuffleWall(108, seed);
    Game g(false, wall);
    vector<Replies> prefix;
    while (!g.done()) {
        auto v = g.view(seat);
        auto r = act(g, policy);
        if (v.phase == "START" || v.legal.size() < 2 || step++ != target) {
            g.advance(r);
            prefix.push_back(r);
            continue;
        }
        auto x = actor::Observation(v).choices();
        vector<Row> rows(x.size());
        for (size_t i = 0; i < x.size(); i++) {
            auto &row = rows[i];
            row.x = x[i];
            row.meta = {float(seed - 154650000),
                        float(seat),
                        float(target),
                        float(x.size()),
                        float(i),
                        float(v.legal[i] == r[seat]),
                        float(v.left[0]),
                        float(policy[(seat + 1) % 4]),
                        float(policy[(seat + 2) % 4]),
                        float(policy[(seat + 3) % 4]),
                        float(check)};
        }
        for (int k = 0; k < 4; k++) {
            auto h = k ? training::replicate(g, wall, prefix, gen) : g;
            if (k && (act(h, policy) != r || actor::Observation(h.view(seat)).choices() != x))
                throw std::logic_error("past changed");
            for (size_t i = 0; i < x.size(); i++) {
                auto q = r;
                q[seat] = v.legal[i];
                follow(h, q, policy, seat, k, check && k == 0, rows[i]);
            }
        }
        out.write(reinterpret_cast<const char *>(rows.data()), rows.size() * sizeof(Row));
        return;
    }
}
} // namespace
int main(int argc, char **argv) {
    if (argc != 4)
        return 2;
    int first = std::stoi(argv[1]), n = std::stoi(argv[2]);
    if (first < 154650000 || n <= 0 || first > 154725536 - n)
        return 2;
    std::ofstream out(argv[3], std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    for (int i = 0; i < n; i++)
        record(first + i, out);
    out.close();
}
