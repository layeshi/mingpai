#pragma once
#include "b15_shape_draw.hpp"
#include <optional>
#include "b15_actor.hpp"
#include "b13.hpp"
#include "../lab/cs_outcome.hpp"
namespace mingju::regional {
inline Table Table::simulatedChangsha(const View &v, const array<array<int, 27>, 4> &deal,
                                      const vector<int> &stock) {
    // No existing game instance enters this factory. Every unknown tile must come from deal.
    belief::Public board(v);
    if (board.status || int(stock.size()) != board.remaining)
        throw std::invalid_argument("ineligible view");
    vector<int> all;
    for (int t = 0; t < 27; t++)
        for (int k = 0; k < 4; k++)
            all.push_back(t);
    Table g(false, all, v.gold ? Changsha::Gold : Changsha::Legacy, v.dealer);
    g.passedValue = v.passedValue;
    for (int i = 0; i < 4; ++i) g.locked[i] = v.lockedSeats[i];
    for (int t : stock) g.diceState = (g.diceState ^ unsigned(t + 1)) * 16777619u;
    g.phase = v.phase;
    g.actor = v.seat;
    g.tile = v.tile;
    g.wall = stock;
    g.hands[v.seat] = v.hand;
    g.packs[v.seat] = v.packs;
    g.visible = v.visible;
    g.discarded = v.discarded;
    g.river = v.river;
    g.turn = v.river.size;
    g.lastTurn = v.lastTurn;
    g.lastDiscard = v.lastDiscard;
    auto rest = board.unseen;
    for (int i = 0; i < 3; i++) {
        int s = (v.seat + 1 + i) % 4;
        g.hands[s] = {};
        for (int t = 0; t < 27; t++) {
            if (deal[i][t] < 0 || deal[i][t] > rest[t])
                throw std::invalid_argument("opponent tile");
            g.hands[s][t] = deal[i][t];
            rest[t] -= deal[i][t];
            if (v.exposed[s][t] == 3)
                g.packs[s].push_back({2, t, 1});
            else if (v.exposed[s][t])
                throw std::invalid_argument("ambiguous pack");
        }
        if (std::accumulate(g.hands[s].begin(), g.hands[s].end(), 0) != board.slots[i])
            throw std::invalid_argument("opponent size");
    }
    if (rest != deal[3])
        throw std::invalid_argument("stock composition");
    for (int t : stock)
        if (--rest.at(t) < 0)
            throw std::invalid_argument("stock draw");
    if (g.view(v.seat).legal != v.legal)
        throw std::logic_error("simulation changed legal actions");
    return g;
}
namespace simulation {
using Outcome = sampled::Outcome;
inline Outcome continuation(Table g, int seat, const string &action) {
    Replies r{"PASS", "PASS", "PASS", "PASS"};
    r[seat] = action;
    g.advance(r);
    int steps = 0;
    while (!g.done()) {
        if (++steps > 350)
            throw std::logic_error("simulation failed to finish");
        for (int s = 0; s < 4; s++) {
            auto v = g.view(s);
            r[s] = v.legal.size() == 1 ? v.legal.front() : (s == seat ? b13(v) : choose(v, -1)).action;
        }
        g.advance(r);
    }
    return sampled::utility(g, seat);
}
struct Trial {
    string first, second;
    float margin = 0;
    int samples = 0, left = 0;
    Outcome sum{};
    Trial(const View &v, int count, bool wide = false, int proposals = 0) : left(v.left[0]) {
        if (v.legal.size() == 1) {
            first = v.legal.front();
            return;
        }
        auto rows = actor::Observation(v).choices();
        vector<float> score;
        for (auto &x : rows)
            score.push_back(actor::forward(x, 785)[0]);
        int i = std::max_element(score.begin(), score.end()) - score.begin();
        first = v.legal[i];
        if (v.left[0] <= 0 || v.left[0] > (wide ? 36 : 24) || v.actor != v.seat ||
            !std::all_of(v.legal.begin(), v.legal.end(), [](auto &a) { return a.find("PLAY ") == 0; }))
            return;
        auto top = score[i];
        score[i] = -1.e30f;
        int j = std::max_element(score.begin(), score.end()) - score.begin();
        margin = top - score[j];
        if (margin > (wide ? 1.35f : .65f))
            return;
        belief::Public info(v);
        if (info.status)
            return;
        for (int s = 0; s < 4; s++)
            if (s != v.seat)
                for (int t = 0; t < 27; t++)
                    if (v.exposed[s][t] != 0 && v.exposed[s][t] != 3)
                        return;
        second = v.legal[j];
        belief::Board board{};
        for (int s = 0; s < 3; s++)
            for (int t = 0; t < 27; t++)
                board[s][t] = info.encode(v, s, t);
        belief::Model model(info, [&](int s, int t) { return board[s][t]; });
        std::optional<belief::Shaped> shaped;
        if (proposals)
            shaped.emplace(board);
        unsigned seed = 613517u + v.seat;
        for (int k = 0; k < 27; k++)
            seed = seed * 31u + v.hand[k] + 7 * v.visible[k];
        for (int k = 0; k < v.river.size; k++)
            seed = seed * 31u + v.river.tile[k];
        std::mt19937 rng(seed);
        for (int n = 0; n < count; n++) {
            auto deal = shaped ? shaped->sample(model, rng, proposals, 1.f) : model.sample(rng);
            vector<int> stock;
            for (int t = 0; t < 27; t++)
                for (int k = 0; k < deal[3][t]; k++)
                    stock.push_back(t);
            std::shuffle(stock.begin(), stock.end(), rng);
            auto g = Table::simulatedChangsha(v, deal, stock);
            auto a = continuation(g, v.seat, first), b = continuation(g, v.seat, second);
            for (int k = 0; k < 8; k++)
                sum[k] += b[k] - a[k];
            samples++;
        }
    }
    string pick(const Balance &w) const {
        if (!samples || !w[1] || (w[23] == 791 && (left > 24 || margin > .65f)) || veto(w))
            return first;
        auto &y = sum;
        float value = y[0] + .01f * (w[2] * y[1] + w[3] * y[2] - w[4] * y[3] - w[5] * y[4] +
                                     w[6] * y[5] + w[7] * y[6]);
        return value > .01f * (w[8] + w[9] * margin) * samples ? second : first;
    }
    bool veto(const Balance &w) const {
        return (w[10] && sum[3] > 0) || (w[11] && sum[2] <= 0) || (w[12] && margin > .01f * w[12]);
    }
};
inline bool enabled(const Balance &w) { return w[23] == 791 || w[23] == 792 || w[23] == 793; }
inline vector<string> moves(const View &v, const vector<Balance> &arms) {
    bool wide = std::any_of(arms.begin(), arms.end(), [](auto &w) { return w[23] == 792; });
    std::optional<Trial> ordinary, shaped;
    vector<string> result;
    for (auto &w : arms) {
        bool useShape = w[23] == 793;
        auto &q = useShape ? shaped : ordinary;
        if (!q)
            q.emplace(v, 16, useShape || wide, useShape ? 64 : 0);
        result.push_back(q->pick(w));
    }
    return result;
}
} // namespace simulation
} // namespace mingju::regional
