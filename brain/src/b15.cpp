#include "b15.hpp"
#include "b15_claim.hpp"
#include "b15_context.hpp"
#include "b12.hpp"
#include "b14.hpp"
#include "b15_roll.hpp"
#include "b15_expert_rank.hpp"
#include "b15_wait_rank.hpp"
#include "b15_pursuit.hpp"
#include "b15_live_wait_rank.hpp"
#include "b15_claim_value_rank.hpp"
#include "b15_duel_rank.hpp"
#include "b15_flexible.hpp"
#include "b15_commit_rank.hpp"
#include "b15_contrast_rank.hpp"
#include "b15_simulated.hpp"
#include "b15_transition.hpp"
#include "b15_retain.hpp"
#include "b15_arrival.hpp"
#include "b15_prewait.hpp"
#include "b15_table.hpp"
#include "b15_position.hpp"
#include "b15_singles.hpp"
#include "b15_window.hpp"
#include "b15_later.hpp"
#include "b15_suit_choice.hpp"
#include "b15_switching.hpp"
#include "b15_families.hpp"
#include "b15_compound.hpp"
#include "b15_replicas.hpp"
#include "b15_reward_parts.hpp"
#include "b15_high_claim.hpp"
#include "b15_paths_rank.hpp"
#include "b15_post_rank.hpp"
#include "b15_diverse_rank.hpp"
#include "b15_dual.hpp"
#include "b15_history_eval.hpp"
#include "b15_open.hpp"
#include "b15_clear.hpp"
#include "b15_policy.hpp"
#include "b15_safe.hpp"
#include "b15_closing.hpp"
#include "b15_sc_accept_rank.hpp"
#include "b15_exchange.hpp"
#include "b15_incoming.hpp"
#include "b15_offer.hpp"
#include "b15_declare.hpp"
#include "b15_pairs.hpp"
#include "b15_strategy.hpp"
#include "value_net.hpp"
#include <numeric>
namespace mingju::regional {
namespace balance::pursuit {
#include "csPursuit.inc"
inline bool enabled(const Balance &w) { return w[23] >= 551 && w[23] <= 556; }
inline string decide(const Choice &c, const Balance &w) {
    if (c.regularMove == c.extraMove || w[1] == 0)
        return c.regularMove;
    if (w[1] < 0)
        return c.extraMove;
    float delta = std::inner_product(c.x.begin(), c.x.end(), csPursuit[w[23] - 551], 0.f);
    delta += .001f * w[2] + .01f * (w[3] * c.x[2] - w[4] * c.x[3] - w[5] * c.x[4]);
    return delta < 0 ? c.extraMove : c.regularMove;
}
} // namespace balance::pursuit
namespace balance {
#include "csRoll.inc"
#include "csPreference.inc"
#include "scPreference.inc"
#include "scLimits.inc"
inline bool hasPreference(const Balance &w) {
    return (w[23] >= 411 && w[23] <= 416) || (w[23] >= 421 && w[23] <= 426);
}
vector<string> preferred(const View &v, const vector<Balance> &arms) {
    auto &base = arms.front();
    auto choices = shortlist(v, std::clamp(base[0], 1, 12), 0, base[23] >= 421 ? 501 : 0);
    if (choices.empty())
        return vector<string>(arms.size(), b14(v).action);
    plans::Supply pool(v);
    vector<float> best(arms.size(), -1e9f);
    vector<string> moves(arms.size());
    for (auto &o : choices) {
        auto x = routeProfile(v, o, pool);
        for (size_t i = 0; i < arms.size(); i++) {
            auto &w = arms[i];
            float u = std::inner_product(x.begin(), x.end(), csPreference[w[23] % 10 - 1], 0.f);
            float score =
                o.prior + .01f * (w[1] * (u - o.prior) + w[9] * o.x[160] + w[10] * o.x[161] -
                                  w[11] * x[4] - w[12] * x[5] + w[15] * o.x[190] + w[16] * o.x[189]);
            if (score > best[i]) {
                best[i] = score;
                moves[i] = o.action;
            }
        }
    }
    return moves;
}
Decision rollout(const View &v, const Balance &w) {
    auto choices = shortlist(v, w[0]);
    if (choices.empty())
        return b14(v);
    plans::Supply pool(v);
    float best = -1e10f;
    string pick;
    for (auto &o : choices) {
        auto x = routeProfile(v, o, pool);
        array<float, 8> y{};
        for (int i = 0; i < 8; i++)
            y[i] = std::inner_product(x.begin(), x.end(), csRoll[w[23] - 401][i], 0.f);
        auto [net, win, high, loss, cost, self, big, other] = y;
        float z = o.prior + .01f * (w[1] * (net - o.prior) + w[2] * win + w[3] * high - w[4] * loss -
                                    w[5] * cost + w[6] * self + w[7] * big - w[8] * other +
                                    w[9] * o.x[160] + w[10] * o.x[161] - w[11] * x[4] - w[12] * x[5] +
                                    w[15] * o.x[190] + w[16] * o.x[189]);
        if (z > best) {
            best = z;
            pick = o.action;
        }
    }
    return {pick, "按相同起点的完整对局比较做大牌、和牌与放铳代价"};
}

#include "scCorrection.inc"
#include "scTrade.inc"
float tactical(const adapt::Input &a, const array<float, 8> &q, int index) {
    auto [net, win, high, loss, cost, ready, kong, self] = q;
    float late = 1 - a[34], risk = a[38], now = a[16], rich = a[62];
    const array<float, 32> terms{
        net,         win,          high,         -loss,       -cost,        ready,        kong,
        self,        -risk,        -now,         a[36],       a[37],        -risk * late, -loss * late,
        win * late,  high * late,  rich * loss,  rich * risk, risk * a[40], loss * a[40], risk * a[52],
        a[25] * win, a[25] * high, a[25] * loss, a[20],       a[19],        a[33],        a[52],
        a[57],       a[60],        a[64],        a[66]};
    return std::inner_product(terms.begin(), terms.end(), tradeWeights[index], 0.f);
}

#include "focusDual.inc"
#include "scDual.inc"
#include "swapDual.inc"
#include "lackDual.inc"
#include "scLack.inc"
#include "scPairs.inc"
#include "scSwap.inc"
#include "scDeclare.inc"
Decision openingDecision(const View &v, const Balance &w) {
    bool swap = v.phase == "SWAP";
    if (!swap && w[1] >= 4000 && w[1] <= 5100 && w[1] % 200 <= 100) {
        int model = (w[1] - 4000) / 200;
        float weight = w[1] % 200 * .01f;
        float best = -1.e9f;
        string choice;
        for (auto &action : v.legal) {
            auto x = gift::declaration(v, action);
            float score =
                x[184] + weight * std::inner_product(x.begin(), x.end(), scDeclare[model], 0.f);
            if (score > best) {
                best = score;
                choice = action;
            }
        }
        return {choice, "比较定缺后的做牌机会和被迫清缺的放铳损失"};
    }
    if (swap && w[0] >= 4000 && w[0] <= 5100 && w[0] % 200 <= 100)
        return gift::compareSwaps(v, w[0]);
    if (swap && w[0] >= 6000 && w[0] <= 9100 && w[0] % 1000 <= 100)
        return gift::select(v, w);
    bool integrate = swap && w[0] >= 1001 && w[0] <= 3100;
    vector<std::pair<float, string>> ranking;
    if (!w[swap ? 0 : 1])
        return b12(v);
    float best = -1e9f;
    string pick;
    for (auto &a : v.legal) {
        auto x = opening(v, a);
        auto y = swap ? infer<8>(x, scSwap) : infer<8>(x, scLack);
        auto [win, high, pure, top, self, loss, kong, net] = y;
        float value = net * 5 + w[2] * .01f * win - w[3] * .01f * loss + w[4] * .01f * high;
        int share = integrate ? 100 : w[swap ? 0 : 1];
        if (share > 1) {
            auto input = exchange::encode(v, a);
            auto z = swap ? utility<176>(input, swapDual) : utility<176>(input, lackDual);
            float u = z[0] + .01f * (w[2] * z[1] + w[4] * z[2] - w[3] * z[3]);
            value += share * .01f * (u - value);
        }
        if (integrate)
            ranking.emplace_back(value, a);
        if (value > best) {
            best = value;
            pick = a;
        }
    }
    if (integrate) {
        std::stable_sort(ranking.begin(), ranking.end(),
                         [](auto &a, auto &b) { return a.first > b.first; });
        int kind = w[0] / 1000;
        auto incoming = exchange::distribution(v, kind == 1 ? 24 : kind == 2 ? 48 : 96);
        float weight = (w[0] % 1000) * .01f;
        best = -1e9f;
        int j = 0;
        for (auto &[score, action] : ranking) {
            if (j++ >= 6 || score < ranking.front().first - .55f)
                break;
            float value =
                score + weight * (exchange::forecast(v, action, incoming, w, lackDual) - score);
            if (value > best) {
                pick = action;
                best = value;
            }
        }
        return {pick, "按未见牌模拟换入方案，再比较定缺后的预期得分和风险"};
    }
    return {pick, "按开局模拟的净分、和牌和放铳风险比较"};
}
// This scratch space belongs to one decision at one information set only.
struct EvaluationMap {
    std::vector<std::optional<Features>> features;
    std::vector<std::optional<adapt::Input>> profiles;
    explicit EvaluationMap(size_t n) : features(n), profiles(n) {}
};
Decision scoreActions(const View &v, const Balance &w, const Board &board, EvaluationMap *shared,
                      vector<Proposal> *trace = nullptr) {
    // Bits in the search setting select separately testable endgame terms.
    bool late = w[7] & 2, preserve = w[7] & 4, settled = w[7] & 8;
    bool fewer = v.previousLiability > 0 && settled;

    int count = 0;
    float best = -1e9f;
    string pick;
    if (board.actions.empty())
        throw std::logic_error("no actions");
    for (auto &o : board.actions) {
        if (count++ >= w[6] && o.op != "PASS" && o.op != "HU")
            continue;
        bool trade = w[5] >= 3001 && w[5] <= 3003;
        bool adjust = trade || (w[5] >= 2001 && w[5] <= 2003);
        float tilt = 0;
        bool focused = adjust || (w[5] >= 1000 && w[5] <= 1100);
        auto x = [&]() {
            if (!shared)
                return board.features(o, w[7]);
            auto &stored = shared->features.at(count - 1);
            if (!stored)
                stored = board.features(o, w[7]);
            return *stored;
        }();
        auto &coefs = scPairs[focused ? 0 : std::clamp(w[5] - 1, 0, 2)];
        array<float, 8> pred{};
        for (int i = 0; i < 8; i++)
            pred[i] = std::inner_product(x.begin(), x.end(), coefs[i], 0.f);
        if (w[7] && w[22]) {
            auto q = utility<178>(x, scDual);
            for (int i = 0; i < 8; i++)
                pred[i] += w[22] * .01f * (q[i] - pred[i]);
        }
        if (focused) {
            auto input = [&]() {
                if (!shared)
                    return adapt::profile(board, o, adapt::fromFeatures(x));
                auto &stored = shared->profiles.at(count - 1);
                if (!stored)
                    stored = adapt::profile(board, o, adapt::fromFeatures(x));
                return *stored;
            }();
            if (adjust) {
                for (int i = 0; i < 8; i++)
                    pred[i] = std::inner_product(input.begin(), input.end(),
                                                 correction[trade ? 0 : w[5] - 2001][i], 0.f);
                if (trade)
                    tilt = tactical(input, pred, w[5] - 3001) - pred[0];
            } else {
                auto z = utility<208>(input, focusDual);
                for (int i = 0; i < 8; i++)
                    pred[i] += (w[5] - 1000) * .01f * (z[i] - pred[i]);
            }
        }
        auto [net, win, big, loss, cost, check, kong, self] = pred;
        float val = net + tilt +
                    .01f * (w[8] * win + w[9] * big - w[10] * loss - w[11] * cost + w[12] * o.score +
                            w[13] * check + w[14] * kong + w[15] * self);
        if (o.t >= 0) {
            auto d = board.odds[o.t];
            if (w[23]) {
                auto z = updatedRisk(v, o.t, w[23] < 0);
                float delta = z[0] - d.risk;
                float extra = z[1] + 2 * z[2] - d.big - 2 * d.pure;
                val -= std::abs(w[23]) * .01f *
                       ((1.5f + .01f * w[10] + (trade ? 5.5f : 0.f)) * delta + extra +
                        2.5f * (z[3] - d.gang) + .12f * (z[4] - d.peng));
            }
            val -= .01f *
                   (w[16] * d.risk + w[17] * (d.big + 2 * d.pure) + w[18] * d.gang + w[19] * d.peng);
        }
        if (late && o.op != "HU" && v.left[0] <= 15) {
            // The judge checks all legal waits at exhaustion even when a
            // wait is already exhausted in the public record.
            int points = ready(o.h, o.p, board.m);
            float turns = float(v.left[0]) / (board.active + 1);
            float urgency = 1.f / (1.f + turns * turns * .35f);
            if (points)
                val += urgency * (.65f + .16f * points);
        }
        if (preserve && o.t >= 0) {
            auto &d = board.odds[o.t];
            if (o.h[o.t] == 2 && board.unseen(o.t) > 0)
                val -= .23f * std::min(1.f, d.give + 8 * d.stock);
            val -= .55f * d.gang;
            if (o.op == "PENG")
                val += .06f * std::min(1.f, 18 * board.odds[v.tile].stock);
        }
        if (fewer) {
            // A further payment counts in full in both net and expense.
            // After the first one, protect the amount and value recovery.
            float frequency = trade ? 5.5f + w[10] * .01f : w[10] * .01f;
            val += frequency * loss - .18f * cost - .01f * w[9] * .4f * big + .12f * check;
        }
        if (o.op == "HU")
            val += .01f * w[20];
        if (o.op == "PENG")
            val += .01f * w[21];
        if (trace)
            trace->push_back({o.op, policyInput(board, o, x, pred, val), o.t});
        if (val > best) {
            pick = o.op;
            best = val;
        }
    }
    return {pick, "比较后续收益、和牌机会和放铳损失"};
}
Decision proposals(const View &v, const Balance &w, vector<Proposal> &items) {
    return scoreActions(v, w, Board(v), nullptr, &items);
}
#include "scPolicy.inc"
#include "b15_blend.hpp"
#include "b15_contrast.hpp"
#include "b15_closing_score.hpp"
#include "scClosing.inc"
inline bool useClosing(const Balance &w) { return w[5] >= 5201 && w[5] <= 5206; }
inline vector<string> lastMoves(const View &v, const vector<Balance> &arms) {
    if (!closing(v)) {
        if (!branch(v))
            return vector<string>(arms.size(), balanceAction(v, closingBase()).action);
        vector<Balance> early;
        for (auto &w : arms) {
            auto policy = closingBase();
            if (w[19] > 0) {
                policy[6] = policy[7] = policy[12] = policy[15] = 6;
                policy[23] = w[19];
            }
            policy[17] = w[17];
            policy[21] = w[18];
            early.push_back(policy);
        }
        vector<Proposal> candidates;
        proposals(v, teacherPolicy(), candidates);
        return blended(v, candidates, early);
    }
    auto options = choicesAtEnd(v);
    vector<string> moves(arms.size());
    vector<float> scores(arms.size(), -1.e9f);
    for (auto &o : options) {
        auto &x = o.x;
        for (size_t i = 0; i < arms.size(); i++) {
            auto &w = arms[i];
            float score = x[9];
            if (v.left[0] <= w[7]) {
                int model = w[5] - 5201;
                if (v.previousLiability > 0 && w[14] >= 1 && w[14] <= 6)
                    model = w[14] - 1;
                if (v.previousLiability == 0 && w[15] >= 1 && w[15] <= 6 &&
                    std::find(v.legal.begin(), v.legal.end(), "HU") != v.legal.end())
                    model = w[15] - 1;
                float adjust = std::inner_product(x.begin(), x.end(), scClosing[model], 0.f);
                score += .01f * (w[6] * adjust + w[8] * x[1] + w[9] * x[2] - w[10] * x[3] -
                                 w[11] * x[4] + w[13] * x[5]);
            }
            if (score > scores[i]) {
                moves[i] = o.op;
                scores[i] = score;
            }
        }
    }
    return moves;
}
#include "scSafer.inc"
inline bool useSafety(const Balance &w) { return w[5] >= 5101 && w[5] <= 5106; }
inline string pickSafe(const View &v, const Contrast &pair, const Balance &w) {
    if (pair.second.empty() || !w[6])
        return pair.first;
    if (w[8] == 1 && v.actor != v.seat)
        return pair.first;
    if (w[8] == 2 && std::find(v.legal.begin(), v.legal.end(), "HU") != v.legal.end())
        return pair.first;
    float prior = pair.difference[9];
    float forecast =
        std::inner_product(pair.difference.begin(), pair.difference.end(), scSafer[w[5] - 5101], 0.f);
    float value = prior + .01f * w[6] * (forecast - prior) + .001f * w[7];
    return value < 0 ? pair.second : pair.first;
}
#include "b15_width.hpp"
inline bool learnedPolicy(const Balance &w) {
    return (w[5] >= 4001 && w[5] <= 4003) || (w[5] >= 4101 && w[5] <= 4106) ||
           (w[5] >= 4201 && w[5] <= 4206);
}
Decision rerank(const vector<Proposal> &proposals, const Balance &w) {
    float best = -1e9f;
    string move;
    for (auto &o : proposals) {
        const auto &x = o.x;
        if ((w[5] >= 4101 && w[5] <= 4106) || (w[5] >= 4201 && w[5] <= 4206)) {
            auto &coeff = w[5] >= 4201 ? scLimits[w[5] - 4201] : scPreference[w[5] - 4101];
            float u = std::inner_product(x.begin(), x.end(), coeff, 0.f);
            float score = x[8] + .01f * (w[22] * (u - x[8]) + w[8] * x[1] + w[9] * x[2] - w[10] * x[3] -
                                         w[11] * x[4] - w[16] * x[188]);
            if (score > best) {
                best = score;
                move = o.op;
            }
            continue;
        }
        array<float, 8> y{};
        for (int i = 0; i < 8; i++)
            y[i] = std::inner_product(x.begin(), x.end(), scPolicy[w[5] - 4001][i], 0.f);
        auto [net, win, high, loss, cost, check, kong, self] = y;
        float u = net + .01f * (w[8] * win + w[9] * high - w[10] * loss - w[11] * cost + w[13] * check +
                                w[14] * kong + w[15] * self - w[16] * x[188] -
                                w[17] * (x[189] + 2 * x[190]) - w[18] * x[191] - w[19] * x[192] +
                                w[20] * (o.op == "HU") + w[21] * (o.op == "PENG"));
        float score = x[8] + w[22] * .01f * (u - x[8]);
        if (score > best) {
            best = score;
            move = o.op;
        }
    }
    if (move.empty())
        throw std::logic_error("empty proposals");
    return {move, "按两个选择的完整结算差值权衡得分和放铳风险"};
}
} // namespace balance
mcr::Decision balanceAction(const mcr::View &v, const Balance &w) {
    if (v.phase == "SEA" || v.phase == "BLOOM" || v.phase == "CANNON") return choose(v, -1);
    if (v.legal.size() == 1)
        return {v.legal.front(), "only"};
    if (v.phase == "SWAP" || v.phase == "LACK")
        return balance::openingDecision(v, w);
    if (v.lack[v.seat] >= 0 && balance::offerwin::enabled(w))
        return {balance::offerwin::select(v, {w}).front(), "比较立即和牌和等待自摸的净分及放铳损失"};
    if (v.lack[v.seat] >= 0 && balance::useClosing(w))
        return {balance::lastMoves(v, {w}).front(), "按剩余摸牌机会比较和牌、查叫和放铳损失"};
    if (v.lack[v.seat] >= 0 && balance::useSafety(w))
        return {balance::pickSafe(v, balance::protect(v, w[9] == 1), w),
                "比较更安全的选择能否保住得分和大牌机会"};
    if (balance::width::enabled(w, v.lack[v.seat] >= 0))
        return {balance::width::select(v, {w}).front(), "核对吃碰后的实际弃牌，再比较和牌与放铳风险"};
    if (v.lack[v.seat] < 0 && post::enabled(w))
        return {post::rank(v, {w}).front(), "区分吃后和碰后弃牌的和牌收益及风险"};
    if (v.lack[v.seat] < 0 && paths::enabled(w))
        return {paths::rank(v, {w}).front(), "比较保留大牌和尽快和牌两种后续打法的预计得失"};
    if (v.lack[v.seat] < 0 && claim_reward::enabled(w))
        return {claim_reward::moves(v, {w}).front(), "按两套策略的吃碰分歧与预计收益决定是否改吃"};
    if (v.lack[v.seat] < 0 && reward_parts::enabled(w))
        return {reward_parts::moves(v, {w}).front(), "分别评估打牌、吃碰和当前和牌时的高分机会"};
    if (v.lack[v.seat] < 0 && replicas::enabled(w))
        return {replicas::moves(v, {w}).front(), "用多次结算学习何时可以降低放铳风险"};
    if (v.lack[v.seat] < 0 && compound::enabled(w))
        return {compound::moves(v, {w}).front(), "同时比较吃碰与随后实际可打出的牌"};
    if (v.lack[v.seat] < 0 && families::enabled(w))
        return {families::moves(v, {w}).front(), "按弃牌、吃、碰杠与和牌分别选择打法"};
    if (v.lack[v.seat] < 0 && switching::enabled(w))
        return {switching::moves(v, {w}).front(), "比较两种打法在当前分歧处的预期得分"};
    if (v.lack[v.seat] < 0 && suit_choice::enabled(w))
        return {suit_choice::moves(v, {w}).front(), "比较保留清一色与原选择的实际预期得失"};
    if (v.lack[v.seat] < 0 && later::enabled(w))
        return {later::moves(v, {w}).front(), "估计接和与过后再等的净得分差"};
    if (v.lack[v.seat] < 0 && pungwindow::enabled(w))
        return {pungwindow::moves(v, {w}).front(), "结合将牌与刻子出现的先后估计碰碰胡机会"};
    if (v.lack[v.seat] < 0 && singles::enabled(w))
        return {singles::moves(v, {w}).front(), "比较不同单张的后续配对、得分及放铳机会"};
    if (v.lack[v.seat] < 0 && tablemodel::position::enabled(w))
        return {tablemodel::position::moves(v, {w}).front(), "按不同座位接碰的可能性估计出牌后的得失"};
    if (v.lack[v.seat] < 0 && tablemodel::enabled(w))
        return {tablemodel::moves(v, {w}).front(), "根据三家公开牌联合估计牌墙、进张与放铳风险"};
    if (v.lack[v.seat] < 0 && arrival::two::active(w))
        return {arrival::two::select(v, {w}).front(), "进听前比较随后两次进张做成大牌的机会和风险"};
    if (v.lack[v.seat] < 0 && arrival::enabled(w))
        return {arrival::moves(v, {w}).front(), "比较多种听牌时先自摸或接和的机会"};
    if (v.lack[v.seat] < 0 && reach::enabled(w))
        return {reach::moves(v, {w}).front(), "估计继续保留大牌路线与放弃的整盘得失"};
    if (v.lack[v.seat] < 0 && transition::enabled(w))
        return {transition::moves(v, {w}).front(), w[23] >= 809 ? "比较各合法动作在下一次决策时的预期得失"
                                : w[23] >= 804 ? "根据完整结算估计不同动作的攻防得失"
                                                                : "根据下一次决策的预期局面估计和牌和放铳的得失"};
    if (v.lack[v.seat] < 0 && simulation::enabled(w))
        return {simulation::moves(v, {w}).front(),
                "按全动作策略比较相近弃牌，结合可见信息模拟后续局面"};
    if (v.lack[v.seat] < 0 && actor::enabled(w))
        return {actor::play(v, w[23]), "在本家全部合法动作中选择策略网络评分最高的一项"};
    if (v.lack[v.seat] < 0 && contrast::enabled(w))
        return {contrast::rank(v, {w}).front(), "交换两张候选弃牌的顺序后核对净收益与风险差异"};
    if (v.lack[v.seat] < 0 && commit::enabled(w))
        return {commit::rank(v, {w}).front(), "比较连续保留清一色的预期得分、和牌和放铳风险"};
    if (v.lack[v.seat] < 0 && mates::enabled(w))
        return {mates::rank(v, {w}).front(), "比较保留单张后摸成对子或碰成刻子的机会"};
    if (v.lack[v.seat] < 0 && w[23] == 682)
        return {flush::flexible(v, {w}).front(), "保持已有听口与普通牌进度，再比较清一色机会"};
    if (v.lack[v.seat] < 0 && flush::enabled(w))
        return {flush::select(v, {w}).front(), "核对清一色所缺牌数与提前换打法的风险"};
    if (v.lack[v.seat] < 0 && duel::enabled(w))
        return {duel::select(v, {w}).front(), "按两种打法分歧后的得分、和牌机会和放铳损失比较"};
    if (v.lack[v.seat] < 0 && pace::enabled(w))
        return {pace::rank(v, {w}).front(), "按预计可用摸牌次数和对手大牌风险选择打法"};
    if (v.lack[v.seat] < 0 && claimvalue::enabled(w))
        return {claimvalue::rank(v, {w}).front(), "比较吃碰后实际打牌的风险和保留摸牌机会的得失"};
    if (v.lack[v.seat] < 0 && horizon::enabled(w))
        return {horizon::rank(v, {w}).front(), "比较每种打牌后的小牌、大牌、自摸收益和点铳风险"};
    if (v.lack[v.seat] < 0 && targets::learned(w))
        return {targets::choosePlan(v, {w}).front(), "根据大牌分歧局面的结算得失比较选择"};
    if (v.lack[v.seat] < 0 && targets::enabled(w))
        return {targets::rank(v, {w}).front(), "比较碰碰胡、清一色和七对尚可取得的牌与放铳风险"};
    if (v.lack[v.seat] < 0 && livewait::enabled(w))
        return {livewait::select(v, {w}).front(), "按听口的自摸、接和与弃牌风险比较"};
    if (v.lack[v.seat] < 0 && accept::enabled(w)) {
        if (!accept::offered(v))
            return balanceAction(v, balance::pursuit::regular);
        return {accept::select(v, {w}).front(), "比较立即和牌与保留听口继续摸牌的得失"};
    }
    if (v.lack[v.seat] < 0 && balance::diverse::enabled(w))
        return {balance::diverse::rank(v, {w}).front(), "比较候选行动在相同起点下的实际收益和风险"};
    if (v.lack[v.seat] < 0 && balance::pursuit::enabled(w))
        return {balance::pursuit::decide(balance::pursuit::assess(v), w),
                "只在两种打法分歧时权衡做大牌的收益和风险"};
    if (v.lack[v.seat] < 0 && waits::enabled(w))
        return {waits::rank(v, {w}).front(), "比较当前听口和摸、吃、碰后可能留下的高分听口"};
    if (v.lack[v.seat] < 0 && balance::experts::enabled(w))
        return {balance::experts::rank(v, {w}).front(), "比较争取高分、及早和牌与减少放铳的不同选择"};
    if (v.lack[v.seat] < 0 && balance::hasPreference(w))
        return {balance::preferred(v, {w}).front(), "按同一局面的两种实际结算学习取舍"};
    if (v.lack[v.seat] < 0 && w[23] >= 401 && w[23] <= 403)
        return balance::rollout(v, w);
    if (v.lack[v.seat] < 0)
        return balance::changsha(v, w);
    if (((w[5] >= 4300 && w[5] <= 4305) || w[5] == 4400 || (w[5] >= 4501 && w[5] <= 4508) ||
         (w[5] >= 4601 && w[5] <= 4609) || (w[5] >= 4701 && w[5] <= 4712) ||
         (w[5] >= 4901 && w[5] <= 4912))) {
        if (!balance::branch(v))
            return b14(v);
        vector<balance::Proposal> options;
        balance::proposals(v, balance::teacherPolicy(), options);
        return {balance::blended(v, options, {w}).front(), "结合局面强弱与剩余轮次，权衡高分和防守"};
    }
    if (balance::learnedPolicy(w)) {
        if (!balance::branch(v))
            return b14(v);
        vector<balance::Proposal> options;
        balance::proposals(v, balance::teacherPolicy(), options);
        return balance::rerank(options, w);
    }
    if ((w[7] >> 4) >= 1 && (w[7] >> 4) <= 5 && v.actor == v.seat && w[5] >= 3001 && w[5] <= 3003) {
        int m = v.lack[v.seat];
        if (std::any_of(v.hand.begin() + m * 9, v.hand.begin() + m * 9 + 9,
                        [](int a) { return a > 0; }))
            return balance::clearSuit(v, w[7] >> 4);
    }
    if ((w[5] >= 1 && w[5] <= 3) || (w[5] >= 1000 && w[5] <= 1100) || (w[5] >= 2001 && w[5] <= 2003) ||
        (w[5] >= 3001 && w[5] <= 3003)) {
        if (balance::branch(v))
            return balance::scoreActions(v, w, balance::Board(v), nullptr);
        return b14(v);
    }
    if (w[5]) {
        Style s{};
        std::copy_n(w.begin() + 5, 12, s.begin());
        return routeAction(v, s);
    }
    return b14(v);
}
// For development sweeps only. Legal actions and predictions are shared
// only until the first different choice, never across unrelated tables.
vector<string> balanceMoves(const View &v, const vector<Balance> &weights) {
    if (weights.empty())
        return {};
    if (v.phase == "SEA" || v.phase == "BLOOM" || v.phase == "CANNON")
        return vector<string>(weights.size(), choose(v, -1).action);
    if (weights.size() == 1)
        return {balanceAction(v, weights.front()).action};
    if (v.legal.size() == 1)
        return vector<string>(weights.size(), v.legal.front());
    vector<string> moves;
    if (v.lack[v.seat] < 0 && std::all_of(weights.begin(), weights.end(), claim_reward::enabled))
        return claim_reward::moves(v, weights);
    if (v.lack[v.seat] < 0 && std::all_of(weights.begin(), weights.end(), reward_parts::enabled))
        return reward_parts::moves(v, weights);
    if (v.lack[v.seat] < 0 && std::all_of(weights.begin(), weights.end(), replicas::enabled))
        return replicas::moves(v, weights);
    if (v.lack[v.seat] < 0 && std::all_of(weights.begin(), weights.end(), compound::enabled))
        return compound::moves(v, weights);
    if (v.lack[v.seat] < 0 && std::all_of(weights.begin(), weights.end(), families::enabled))
        return families::moves(v, weights);
    if (v.lack[v.seat] < 0 && std::all_of(weights.begin(), weights.end(), switching::enabled))
        return switching::moves(v, weights);
    if (v.lack[v.seat] < 0 && std::all_of(weights.begin(), weights.end(), suit_choice::enabled))
        return suit_choice::moves(v, weights);
    if (v.lack[v.seat] < 0 && std::all_of(weights.begin(), weights.end(), later::enabled))
        return later::moves(v, weights);
    if (v.lack[v.seat] < 0 && std::all_of(weights.begin(), weights.end(), pungwindow::enabled))
        return pungwindow::moves(v, weights);
    if (v.lack[v.seat] < 0 && std::all_of(weights.begin(), weights.end(), singles::enabled))
        return singles::moves(v, weights);
    if (v.lack[v.seat] < 0 && std::all_of(weights.begin(), weights.end(), tablemodel::position::enabled))
        return tablemodel::position::moves(v, weights);
    if (v.lack[v.seat] < 0 && std::all_of(weights.begin(), weights.end(), tablemodel::enabled))
        return tablemodel::moves(v, weights);
    if (v.lack[v.seat] < 0 && std::all_of(weights.begin(), weights.end(), arrival::two::active))
        return arrival::two::select(v, weights);
    if (v.lack[v.seat] < 0 && std::all_of(weights.begin(), weights.end(), arrival::enabled))
        return arrival::moves(v, weights);
    if (v.lack[v.seat] < 0 && std::all_of(weights.begin(), weights.end(), reach::enabled))
        return reach::moves(v, weights);
    if (v.lack[v.seat] < 0 && std::all_of(weights.begin(), weights.end(), transition::enabled))
        return transition::moves(v, weights);
    if (v.lack[v.seat] < 0 && std::all_of(weights.begin(), weights.end(), simulation::enabled))
        return simulation::moves(v, weights);
    if (v.lack[v.seat] < 0 && std::any_of(weights.begin(), weights.end(), actor::enabled)) {
        auto rows = actor::Observation(v).choices();
        for (auto &w : weights)
            moves.push_back(actor::enabled(w) ? actor::pick(v, rows, w[23])
                                              : balanceAction(v, w).action);
        return moves;
    }
    auto all = [&](auto f) { return std::all_of(weights.begin(), weights.end(), f); };
    if (v.phase != "SWAP" && v.phase != "LACK" && v.lack[v.seat] >= 0 &&
        all([](auto &w) { return balance::offerwin::enabled(w); }))
        return balance::offerwin::select(v, weights);
    if (v.phase != "SWAP" && v.phase != "LACK" && v.lack[v.seat] >= 0 &&
        all([](auto &w) { return balance::useClosing(w); }))
        return balance::lastMoves(v, weights);
    if (v.phase == "SWAP" || v.phase == "LACK") {
        if (all([&](auto &w) { return std::equal(w.begin(), w.begin() + 5, weights.front().begin()); }))
            return vector<string>(weights.size(), balanceAction(v, weights.front()).action);
    } else if (v.lack[v.seat] >= 0 &&
               all([&](auto &w) { return balance::useSafety(w) && w[9] == weights.front()[9]; })) {
        auto pair = balance::protect(v, weights.front()[9] == 1);
        for (auto &w : weights)
            moves.push_back(balance::pickSafe(v, pair, w));
        return moves;
    } else if (std::any_of(weights.begin(), weights.end(),
                           [&](auto &w) { return balance::width::enabled(w, v.lack[v.seat] >= 0); })) {
        if (all([&](auto &w) {
                return balance::width::enabled(w, v.lack[v.seat] >= 0) &&
                       (v.lack[v.seat] >= 0 || w[21] == weights.front()[21]);
            }))
            return balance::width::select(v, weights);
        for (auto &w : weights)
            moves.push_back(balanceAction(v, w).action);
        return moves;
    } else if (v.lack[v.seat] < 0) {
        if (all([](auto &w) { return post::enabled(w); }))
            return post::rank(v, weights);
        if (all([](auto &w) { return paths::enabled(w); }))
            return paths::rank(v, weights);
        if (all([](auto &w) { return contrast::enabled(w); }))
            return contrast::rank(v, weights);
        if (all([](auto &w) { return commit::enabled(w); }))
            return commit::rank(v, weights);
        if (all([](auto &w) { return mates::enabled(w); }))
            return mates::rank(v, weights);
        if (all([](auto &w) { return w[23] == 682; }))
            return flush::flexible(v, weights);
        if (all([](auto &w) { return flush::enabled(w); }))
            return flush::select(v, weights);
        if (all([](auto &w) { return duel::enabled(w); }))
            return duel::select(v, weights);
        if (all([](auto &w) { return pace::enabled(w); }))
            return pace::rank(v, weights);
        if (all([](auto &w) { return claimvalue::enabled(w); }))
            return claimvalue::rank(v, weights);
        if (all([](auto &w) { return horizon::enabled(w); }))
            return horizon::rank(v, weights);
        if (all([](auto &w) { return targets::learned(w); }))
            return targets::choosePlan(v, weights);
        if (all([](auto &w) { return targets::enabled(w); }))
            return targets::rank(v, weights);
        if (all([](auto &w) { return livewait::enabled(w); }))
            return livewait::select(v, weights);
        if (all([](auto &w) { return accept::enabled(w); }))
            return accept::select(v, weights);
        if (all([](auto &w) { return balance::diverse::enabled(w); }))
            return balance::diverse::rank(v, weights);
        if (all([](auto &w) { return balance::pursuit::enabled(w); })) {
            auto c = balance::pursuit::assess(v);
            for (auto &w : weights)
                moves.push_back(balance::pursuit::decide(c, w));
            return moves;
        }
        if (all([](auto &w) { return waits::enabled(w); }))
            return waits::rank(v, weights);
        if (all([](auto &w) { return balance::experts::enabled(w); }))
            return balance::experts::rank(v, weights);
        if (all([&](auto &w) {
                return balance::hasPreference(w) && w[0] == weights.front()[0] &&
                       w[23] / 10 == weights.front()[23] / 10;
            }))
            return balance::preferred(v, weights);
        int mode = balance::estimator(weights.front()[23]);
        if (all([&](auto &w) {
                return w[0] == weights.front()[0] && !balance::hasPreference(w) &&
                       !balance::experts::enabled(w) && !waits::enabled(w) &&
                       !balance::pursuit::enabled(w) && !balance::diverse::enabled(w) &&
                       !accept::enabled(w) && !livewait::enabled(w) && !targets::enabled(w) &&
                       !targets::learned(w) && !horizon::enabled(w) && !claimvalue::enabled(w) &&
                       !pace::enabled(w) && !duel::enabled(w) && !flush::enabled(w) &&
                       !mates::enabled(w) && !commit::enabled(w) && !contrast::enabled(w) &&
                       !claim_reward::enabled(w) &&
                       !reward_parts::enabled(w) && !replicas::enabled(w) &&
                       !compound::enabled(w) && !families::enabled(w) && !switching::enabled(w) &&
                       !suit_choice::enabled(w) && !later::enabled(w) &&
                       !pungwindow::enabled(w) && !singles::enabled(w) &&
                       !tablemodel::position::enabled(w) &&
                       !tablemodel::enabled(w) &&
                       !arrival::two::active(w) &&
                       !arrival::enabled(w) && !reach::enabled(w) &&
                       !transition::enabled(w) && !simulation::enabled(w) &&
                       !paths::enabled(w) && !post::enabled(w) &&
                       w[23] != 682 && (w[23] < 401 || w[23] > 403) &&
                       balance::estimator(w[23]) == mode;
            })) {
            auto options = balance::shortlist(v, std::clamp(weights.front()[0], 1, 12), 0, mode);
            for (auto &w : weights)
                moves.push_back(balance::changshaRank(v, w, options).action);
            return moves;
        }
    } else if (all([](auto &w) {
                   return ((w[5] >= 4300 && w[5] <= 4305) || w[5] == 4400 ||
                           (w[5] >= 4501 && w[5] <= 4508) || (w[5] >= 4601 && w[5] <= 4609) ||
                           (w[5] >= 4701 && w[5] <= 4712) || (w[5] >= 4901 && w[5] <= 4912));
               })) {
        if (!balance::branch(v))
            return vector<string>(weights.size(), b14(v).action);
        vector<balance::Proposal> options;
        balance::proposals(v, balance::teacherPolicy(), options);
        return balance::blended(v, options, weights);
    } else if (all([](auto &w) { return balance::learnedPolicy(w); })) {
        if (!balance::branch(v))
            return vector<string>(weights.size(), b14(v).action);
        vector<balance::Proposal> options;
        balance::proposals(v, balance::teacherPolicy(), options);
        for (auto &w : weights)
            moves.push_back(balance::rerank(options, w).action);
        return moves;
    } else if (all([](auto &w) {
                   return w[7] != 0 &&
                          ((w[5] >= 2001 && w[5] <= 2003) || (w[5] >= 3001 && w[5] <= 3003));
               })) {
        if (!balance::branch(v)) {
            if (!all([](auto &w) { return w[7] < 16; })) {
                for (auto &w : weights)
                    moves.push_back(balanceAction(v, w).action);
                return moves;
            }
            return vector<string>(weights.size(), b14(v).action);
        }
        balance::Board board(v);
        balance::EvaluationMap shared(board.actions.size());
        for (auto &w : weights)
            moves.push_back(balance::scoreActions(v, w, board, &shared).action);
        return moves;
    }
    for (auto &w : weights)
        moves.push_back(balanceAction(v, w).action);
    return moves;
}
} // namespace mingju::regional
