#include "b15_cs.hpp"
#include "b15_fast.hpp"
#include "b15_supply.hpp"
#include "b15_dual.hpp"
#include <optional>
#include "b15_risk.hpp"
#include "suit_fit.hpp"
#include "b12.hpp"
#include "b14.hpp"
#include "forecast.hpp"
#include "regional.hpp"
#include "value_net.hpp"
#include <numeric>
#include <stdexcept>

namespace mingju::regional {
using namespace mcr;
namespace {
#include "b14_weights.inc"
#include "b14_forecast.inc"
#include "b14_supply.inc"
#include "csSupply.inc"
#include "b14_ahead.inc"
#include "b14_refined.inc"

using training::Ahead;
int unseen(const View &v, int t) { return 4 - v.hand[t] - v.visible[t]; }
struct Cost {
    float hit = 0, big = 0, kong = 0, pung = 0, release = 0;
    float drawAdjustment = 0, chowAdjustment = 0;
};
Cost danger(const View &v, int t) {
    Cost d;
    for (int s = 0; s < 4; ++s) {
        if (s == v.seat || v.lack[s] == t / 9 || v.retired[s])
            continue;

        auto x = forecastInput(v, s, t);
        auto y = v.lack[v.seat] < 0 ? infer<6>(x, csForecast) : infer<6>(x, scForecast);
        d.hit += y[0];
        d.big += v.lack[v.seat] < 0 ? y[1] : y[1] + 2 * y[2];
        d.kong += unseen(v, t) == 3 ? y[3] : 0;
        d.pung += unseen(v, t) >= 2 ? y[4] : 0;
        d.release += y[5];
    }
    return d;
}

// Estimate relative draw and call opportunities. Normalize over the
// currently unseen kinds only. An unavailable tile cannot enter the draw.
void estimateSupply(const View &v, Cost (&costs)[27], bool includeCalls, int stage=0) {
    float pool[27]{}, active[27]{}, direct[27]{}, chiRate[27]{};
    float total = 0, supply = 0, show = 0, immediate = 0, chowSum = 0;
    for (int i = 0; i < 27; ++i) {
        int n = unseen(v, i);
        if (!n)
            continue;
        auto y = infer<6>(probabilityInput(v, i), supplyWeights);
        if(stage>=601 && stage<=605){
            auto newer=balance::utility<192>(balance::availability(v,i),csSupply);
            for(int j=0;j<6;++j)newer[j]=1.f/(1.f+std::exp(-newer[j]));
            if(stage!=602)y[0]=newer[0];
            if(stage!=601)for(int j=1;j<=3;j++)y[j]=newer[j];
            if(stage==604||stage==605){y[4]=newer[4];y[5]=newer[5];}
            if(stage==605){
                y[2]=.4f*y[2]+.6f*std::clamp(newer[6],0.f,1.f);
                y[3]=.5f*y[3]+.5f*std::clamp(newer[7],0.f,1.f);
            }
        }
        pool[i] = n * y[0];
        active[i] = y[1];
        direct[i] = y[2];
        chiRate[i] = y[3];
        total += n;
        supply += pool[i];
        show += active[i];
        immediate += direct[i];
        chowSum += chiRate[i];
        if (includeCalls) {
            costs[i].hit = .5f * (costs[i].hit + y[4]);
            costs[i].big = .5f * (costs[i].big + y[5]);
        }
    }
    if (supply <= 0 || show <= 0 || immediate <= 0 || chowSum <= 0)
        return;
    for (int i = 0; i < 27; ++i) {
        int n = unseen(v, i);
        if (!n)
            continue;
        costs[i].drawAdjustment = (pool[i] / supply - n / total) * .85f;
        if (includeCalls) {
            costs[i].release = .5f * (active[i] / show + direct[i] / immediate);
            costs[i].chowAdjustment = chiRate[i] / chowSum - costs[i].release;
        }
    }
}

// For each unseen tile compare drawing it, claiming a triplet and completing a sequence.
// The B13 network evaluates each possible following discard. The wall and hidden
// opponents are unavailable. Release weights describe relative opportunities.
struct Option {
    float value = 0, won = 0, big = 0, draw = 0, ready = 0, waits = 0, cost = 0;
};
struct Prospects {
    float gain = 0, win = 0, big = 0, draw = 0, ready = 0, waits = 0, weight = 0, risk = 0;
    void add(float probability, Option opt, Option base) {
        if (opt.value <= base.value)
            return;
        gain += probability * (opt.value - base.value);
        win += probability * (opt.won - base.won);
        big += probability * (opt.big - base.big);
        draw += probability * (opt.draw - base.draw);
        ready += probability * opt.ready;
        waits += probability * opt.waits;
        weight += probability;
        risk += probability * opt.cost;
    }
};
Ahead examine(const View &v, Counts cards, vector<Pack> groups, const Cost *costs, const plans::Supply *pool=nullptr,int fast=0) {
    auto full = routeInput(v, cards, groups);
    Ahead row{};
    std::copy(full.begin(), full.end(), row.begin());
    View table = v;
    table.left[0] = std::max(0, v.left[0] - 4);
    int incoming=-1;
    auto eval = [&](const View &w, int out) {
        auto x = handInput(w, cards, groups);
        auto [won, b, f, e, d, l, g, q] = pool?plans::futureHand(x,cards,*pool,incoming,fast):changshaParent(x);
        float loss = out < 0 ? 0 : costs[out].hit + 5 * costs[out].big;
        float val = 1.52f * won + 5 * b + 1.25f * (d + 5 * l) + .04f * x[37] + .1f * x[38];
        return Option{val - loss, won, b, d + 5 * l, x[37], x[38], loss};
    };
    float released = 0;
    int tiles = 0;
    for (int t = 0; t < 27; ++t) {
        if (unseen(v, t) > 0)
            released += costs[t].release;
        tiles += unseen(v, t);
    }
    auto base = eval(v, -1);
    Prospects draw{}, pong{}, chow{}, changes{};
    float self = 0, ron = 0, bigSelf = 0, bigRon = 0, weighted = 0, pair = 0, single = 0,
          future = 0, unsafe = 0;
    float maxDraw = 0, maxCall = 0, trip = 0;
    for (int i = 0; i < 27; ++i) {
        int n = unseen(v, i);
        if (cards[i]) {
            float danger = costs[i].hit + 5 * costs[i].big;
            future += std::min(.2f, danger);
            unsafe += danger > .05f;
        }
        if (!n)
            continue;
        float p = float(n) / tiles + costs[i].drawAdjustment;
        float r = costs[i].release / std::max(.001f, released);
        if (cards[i] == 2)
            pair += r;
        if (cards[i] == 1)
            single += r;
        if (cards[i] == 3)
            trip += r;
        ++cards[i];
        int pay = points(cards, groups, -1, v.gold);
        if (pay) {
            self += p;
            ron += r;
            if (pay > 1) {
                bigSelf += p;
                bigRon += r;
            }
            weighted += r * pay;
            --cards[i];
            continue;
        }
        incoming=i;
        ++table.visible[i];
        auto best = [&](int skip) {
            Option z{};
            for (int j = 0; j < 27; ++j)
                if (cards[j] && j != skip) {
                    --cards[j];
                    auto o = eval(table, j);
                    ++cards[j];
                    if (o.value > z.value)
                        z = o;
                }
            return z;
        };
        auto next = best(i);
        draw.add(p, next, base);
        changes.add(p, next, {});
        maxDraw = std::max(maxDraw, next.value);
        --cards[i];
        Option call{};
        if (cards[i] >= 2) {
            cards[i] -= 2;
            groups.push_back({2, i, 1});
            call = best(-1);
            pong.add(r, call, base);
            cards[i] += 2;
            groups.pop_back();
        }
        Option chi{};
        for (int t = std::max(i - 1, 9 * (i / 9) + 1); t <= std::min(i + 1, 9 * (i / 9) + 7); ++t) {
            int a = t - 1 + (i == t - 1), b = t + 1 - (i == t + 1);
            if (!cards[a] || !cards[b])
                continue;
            --cards[a];
            --cards[b];
            groups.push_back({1, t, 1});
            auto z = best(-1);
            if (z.value > chi.value)
                chi = z;
            ++cards[a];
            ++cards[b];
            groups.pop_back();
        }
        chow.add(r + costs[i].chowAdjustment, chi, base);
        maxCall = std::max({maxCall, chi.value, call.value});
        --table.visible[i];
    }
    auto y = infer<8>(full, csRoutes);
    int pos = 96;
    for (auto z : {draw, pong, chow, changes}) {
        for (auto f : {z.gain, z.win, z.big, z.draw, z.ready, z.waits, z.weight, z.risk * 10})
            row[pos++] = f;
    }
    for (auto f : {base.value / 5,
                   base.won,
                   base.big,
                   base.draw,
                   base.ready,
                   base.waits,
                   y[0],
                   y[1],
                   y[4],
                   y[5],
                   self,
                   ron,
                   bigSelf,
                   bigRon,
                   weighted,
                   pair,
                   single,
                   trip,
                   future,
                   unsafe / 10,
                   maxDraw / 6,
                   maxCall / 6,
                   draw.gain + pong.gain * 3 + chow.gain,
                   self + ron * 3,
                   bigSelf + bigRon * 3,
                   draw.ready + pong.ready * 3 + chow.ready,
                   draw.waits + pong.waits * 3 + chow.waits,
                   draw.win + pong.win * 3 + chow.win,
                   draw.big + pong.big * 3 + chow.big,
                   draw.draw + pong.draw * 3 + chow.draw,
                   float(tiles) / 90,
                   released / 12})
        row[pos++] = f;
    return row;
}

} // namespace
Ahead training::features(const View &v, const Counts &cards, const vector<Pack> &groups) {
    Cost costs[27];
    for (int t = 0; t < 27; ++t)
        costs[t] = danger(v, t);
    return examine(v, cards, groups, costs);
}
namespace {
using RankInput = array<float, 256>;
// 0..159 summarize the next draw and possible calls. 160..179 contain
// predictions from the four frozen evaluators. 180..254 describe the
// immediate discard, type of claim, and interactions with table pressure.
// Slot 255 is zero here. Only the offline generator stores a label there.
RankInput contextual(const View &v, const Counts &h, const vector<Pack> &p, const Cost *costs,
                     int t, const string &a,const plans::Supply *pool=nullptr,int fast=0) {
    auto x = examine(v, h, p, costs,pool,fast);
    auto d = infer<8>(x, deepWeights);
    auto e = infer<8>(x, refinedWeights);
    auto r = infer<8>(routeInput(v, h, p), csRoutes);
    auto y = changshaParent(handInput(v, h, p));
    RankInput out{};
    std::copy(x.begin(), x.end(), out.begin());
    int pos = 160;
    for (auto q : {d, e, r, y}) {
        for (auto j : {0, 1, 4, 5})
            out[pos++] = q[j];
        out[pos++] = q[0] + 5 * q[1] + 2 * (q[4] + 5 * q[5]);
    }
    bool pass = a == "PASS", chi = a.find("CHI ") == 0, pong = a == "PENG";
    auto z = t < 0 ? Cost{} : costs[t];
    float play = t >= 0;
    float pressure = x[91];
    float value = d[0] + 5 * d[1] + 2 * (d[4] + 5 * d[5]);
    float risk = z.hit + 5 * z.big;
    for (float k : {z.hit,
                    z.big,
                    z.kong,
                    z.pung,
                    risk * value,
                    z.hit * value,
                    z.pung * value,
                    z.kong * value,
                    float(pass),
                    float(chi),
                    float(pong),
                    float(t < 0 && !pass),
                    float(chi || pong) * value,
                    float(chi) * value,
                    float(pong) * value,
                    float(pass) * value,
                    float(chi) * x[0],
                    float(pong) * x[0],
                    float(pass) * x[0],
                    float(pass) * x[37],
                    float(pong && v.seat == (v.actor + 1) % 4),
                    float(pong && v.seat == (v.actor + 3) % 4),
                    float(t >= 0 && h[t] >= 2),
                    float(t >= 0 && h[t] == 1),
                    float(t >= 0 && t % 3 == 1),
                    t < 0 ? 0.f : t / 26.f,
                    t < 0 ? 0.f : unseen(v, t) / 3.f,
                    z.release,
                    z.pung * pressure,
                    z.pung * x[0],
                    z.kong * x[0],
                    risk * x[0],
                    risk * pressure,
                    float(t >= 0 && v.lastDiscard[t] > 0),
                    float(t >= 0 && h[t] == 0),
                    play * x[37],
                    float(t >= 0 && t % 9 == 0),
                    float(t >= 0 && t % 9 == 8),
                    x[21] * x[66],
                    x[21] * x[67],
                    x[21] * x[68],
                    x[21] * x[69],
                    x[21] * x[70],
                    x[21] * x[27],
                    x[21] * x[26],
                    x[21] * x[25],
                    x[21] * x[29],
                    x[21] * x[30],
                    x[21] * x[17],
                    x[21] * x[18],
                    x[21] * x[19]})
        out[pos++] = k;
    for (int i : {160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171})
        out[pos++] = out[i] * x[0];
    for (int i : {160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171})
        out[pos++] = out[i] * x[91];
    if (pos != 255)
        throw std::runtime_error("overflow");
    return out;
}

#include "b14_rank.inc"
#include "b15_cs_features.hpp"
enum class Stage { First, Refine, Play };
Decision rankRoutes(const View &v, const Style &style, Stage stage, unsigned explore,
                    vector<training::Candidate> *capture = nullptr,
                    vector<balance::Choice> *choices = nullptr,int fast=0) {
    if (v.legal.empty())
        throw std::invalid_argument("no legal action");
    if (v.legal.size() == 1)
        return {v.legal.front(), "only"};
    auto has = [&](const string &op) {
        return std::find(v.legal.begin(), v.legal.end(), op) != v.legal.end();
    };

    if (has("TAKE")) return {"TAKE", "sea"};
    if (has("SHOW"))
        return {"SHOW", "rule"};
    if (v.phase == "SWAP" || v.phase == "LACK")
        return b12(v);
    int missing = v.lack.at(v.seat);
    bool sc = missing >= 0;
    // In Sichuan compare immediate kong receipts with taking the available win.
    if (sc) {
        for (auto &a : v.legal)
            if (a.find("GANG ") == 0) {
                int n = v.hand[parse(a.substr(5))];
                int rivals = 3 - std::count(v.retired.begin(), v.retired.end(), true);
                int gain = n == 3 ? 2 : n == 4 ? rivals * 2 : rivals;
                int cost = v.fan.total * (v.actor == v.seat ? rivals : 1);
                if (!has("HU") || gain >= cost)
                    return {a, "优先收取杠分并补摸"};
            }
    }
    if (has("HU") && (!sc || v.fan.total > 1 || v.left[0] < 8 || v.actor == v.seat))
        return {"HU", "rule"};
    // Style coefficients in hundredths. In Changsha play slot 3 selects
    // a ridge penalty (0, 100, 200 or 300), slots 7 and 8 give
    // the search weight and the proportion of the new first-pass evaluator.
    array<float, 12> factors{};
    std::transform(style.begin(), style.end(), factors.begin(), [](int n) { return n / 100.f; });
    const float win = factors[0], self = factors[1], risk = factors[2], interrupt = factors[3],
                feed = factors[4], pung = factors[5], chow = factors[6], kong = factors[7],
                check = factors[8], readyBonus = factors[9], outs = factors[10],
                keepTriplet = factors[11];
    Cost costs[27]{};
    for (int t = 0; t < 27; t++)
        if (!sc || v.hand[t])
            costs[t] = danger(v, t);
    // Earlier training stages and the first frozen version retain the
    // original estimator. Only the new Changsha policy uses supply.
    bool updated = stage == Stage::Play && !capture && !sc && (style[3] == 345 || style[3] == 301);
    if (updated)
        estimateSupply(v, costs, style[3] == 345, fast);
    struct State {
        Counts cards;
        vector<Pack> packs;
        string action;
        float attack, rating;
        int discard;
    };
    vector<State> states;
    float best = -1e6f;
    string pick;
    if (sc) {
        for (const auto &a : v.legal)
            if (a.find("GANG ") == 0)
                return {a, "杠分与补摸"};
        if (std::accumulate(v.hand.begin() + missing * 9, v.hand.begin() + missing * 9 + 9, 0)) {
            for (auto &a : v.legal) {
                int t = parse(a.substr(5));
                auto d = costs[t];
                float value = unseen(v, t) * .1f - d.hit - d.big;
                if (value > best) {
                    best = value;
                    pick = a;
                }
            }
            return {pick, "依据当前公开牌，按未见张数和放铳风险安排清缺顺序"};
        }
    }
    for (auto &a : v.legal) {
        if (a == "HU") {
            states.push_back({v.hand, v.packs, a, 0, 1.5f + win * .55f, -1});
            continue;
        }
        auto h = v.hand;
        auto packs = v.packs;
        bool chi = a.find("CHI ") == 0;
        bool claim = chi || a == "PENG";
        float bonus = 0;
        if (claim) {
            int t = chi ? parse(a.substr(4)) : v.tile;
            ++h[v.tile];
            for (int i = -1; i <= 1; ++i)
                --h[t + (chi ? i : 0)];
            packs.push_back({chi ? 1 : 2, t, 1});
            bonus = chi ? chow : pung;
        } else if (a.find("BU ") == 0) {
            int t = parse(a.substr(3));
            if (h[t] == 1) {
                --h[t];
                for (auto &p : packs)
                    if (p.type == 2 && p.tile == t)
                        p.type = 3;
            } else {
                h[t] -= v.actor == v.seat ? 4 : 3;
                packs.push_back({3, t, 1});
            }
            bonus = .12f;
        } else if (a.find("OPEN ") == 0)
            continue;
        auto consider = [&](int t) {
            if (t >= 0)
                --h[t];
            auto x = routeInput(v, h, packs);
            auto y = sc ? infer<8>(x, scRoutes) : infer<8>(x, csRoutes);
            if (!sc && check != 1) {
                auto z = changshaParent(handInput(v, h, packs));
                for (int i = 0; i < 8; ++i)
                    y[i] = z[i] * (1 - check) + y[i] * check;
            }
            const auto [won, big, four, eight, drawn, bigDrawn, gang, checkScore] = y;
            float extra = sc ? (x[1] * 3 - 1) : 2;
            float high = sc ? big + 2 * four + 4 * eight : 5 * big;
            float value = win * won + high + self * extra * (drawn + (sc ? 2 : 5) * bigDrawn);
            if (sc)
                value += kong * 6 * gang + check * 4 * checkScore;
            value += readyBonus * x[37] + outs * x[38];
            if (sc)
                value += .12f * x[76] * 2 + .07f * x[75] * 2 + .18f * x[27] + .1f * x[80];
            float attack = value;
            if (t >= 0) {
                auto d = costs[t];
                float cost = d.hit + (sc ? 1.f : 5.f) * d.big;
                value -=
                    risk * cost +
                    (stage == Stage::Play && !sc ? .3f : interrupt) * d.hit * std::max(0.f, value) +
                    feed * (d.pung + 8 * d.kong);
                if (h[t] >= 2)
                    value -= updated ? .02f : keepTriplet;
            }
            value += bonus;
            if (claim && !sc)
                value += .01f * ((v.seat - v.actor + 3) % 4 - 1);
            states.push_back({h, packs, a, attack, value, t});
            if (t >= 0)
                ++h[t];
        };
        if (claim) {
            for (int t = 0; t < 27; ++t)
                if (h[t])
                    consider(t);
        } else
            consider(a.find("PLAY ") == 0 ? parse(a.substr(5)) : -1);
    }
    std::stable_sort(states.begin(), states.end(),
                     [](auto &x, auto &y) { return x.rating > y.rating; });
    if (states.empty())
        throw std::logic_error("no rated action");
    pick = states.front().action;
    best = states.front().rating;
    if (sc)
        return {pick, pick == "HU" ? "及时和牌" : "比较清一色、杠分、查叫与放铳风险"};
    // Preserve PASS in the shortlist even if several different discards
    // after the same call ranked higher in the initial comparison.
    if (updated && v.actor != v.seat && states.size() > 3) {
        auto it = std::find_if(states.begin(), states.end(),
                               [](const auto &a) { return a.action == "PASS"; });
        if (it != states.end() && it > states.begin() + 2 && it->rating >= best - .5f)
            std::iter_swap(it, states.begin() + 2);
    }
    if (choices) {
        std::optional<plans::Supply> pool;
        if(fast>=501 && fast<=503)pool.emplace(v);
        auto emit=[&](const State &s) {
            choices->push_back(describeCS(v,s.cards,s.packs,costs,s.discard,s.action,s.rating,pool?&*pool:nullptr,fast));
        };
        if(explore && states.size()>1) {
            int index=1+explore%std::min<int>(states.size()-1,5);
            if(v.actor!=v.seat && explore%4!=0)
                for(int i=1;i<int(states.size());i++) if(states[i].action!=pick){index=i;break;}
            emit(states.front());
            emit(states[index]);
        }else{
            for(int i=0;i<int(states.size());i++){
                auto &s=states[i];
                if(s.action!="PASS"&&(i>=style[11] || s.rating<best-.75f))continue;
                emit(s);
            }
        }
        return {pick,""};
    }
    if (capture) {
        if (states.size() < 2)
            return {pick, ""};
        auto &first = states[0];
        int index = 1 + ((v.left[0] * 3 + v.seat) % (std::min<int>(5, states.size() - 1)));
        if (v.actor != v.seat) {
            for (int i = 1; i < int(states.size()); i++)
                if (states[i].action != first.action) {
                    index = i;
                    break;
                }
        }
        for (auto ptr : {&first, &states[index]}) {
            auto &s = *ptr;
            capture->push_back({s.action,
                                contextual(v, s.cards, s.packs, costs, s.discard, s.action),
                                s.discard, s.rating});
        }
        return {pick, ""};
    }
    // Only the offline generator samples alternatives, never a live decision.
    if (stage == Stage::Refine && explore % 100 < 14 && states.size() > 1) {
        size_t i = 1 + (explore / 100) % (std::min<size_t>(5, states.size() - 1));
        if (states[i].rating >= best - .5f || explore % 100 < 4)
            pick = states[i].action;
    } else if (v.left[0] > 1 &&
               (stage == Stage::Play || (stage == Stage::Refine && (explore / 100) % 5 == 0))) {
        int count = 0;
        float prior = best;
        best = -100;
        for (auto &state : states) {
            bool play = stage == Stage::Play;
            int width = updated ? style[11] : (play ? 4 : 3);
            if (count++ >= width || state.rating < prior - (play ? .5f : .35f))
                break;
            float val;
            if (play) {
                auto x =
                    contextual(v, state.cards, state.packs, costs, state.discard, state.action);
                int index = style[3] / 100;
                if (index < 0 || index >= 4)
                    throw std::invalid_argument("unknown rank model");
                val = std::inner_product(x.begin(), x.end(), cfWeights[index], 0.f);
                val += (win - 1.4f) * x[160] + (self - .6f) * (x[162] + 5 * x[163]);
                val -=
                    (risk - 1.75f) * (x[180] + 5 * x[181]) + (feed - .06f) * (x[183] + 6 * x[182]);
                val += (pung + .04f) * x[190] + (chow + .03f) * x[189];
                val += readyBonus * x[37] + outs * x[38];
                val = kong * val + (1 - kong) * state.rating;
            } else {
                auto x = examine(v, state.cards, state.packs, costs);
                auto [w, b, f, e, d, l, g, q] = infer<8>(x, deepWeights);
                val = state.rating + .9f * (w * win + 5 * b + self * 2 * (d + 5 * l) +
                                            readyBonus * x[37] + outs * x[38] - state.attack);
            }
            if (val > best) {
                pick = state.action;
                best = val;
            }
        }
    }
    return {pick, v.left[0] > 1 ? "推演下一次摸牌与吃碰，权衡听口收益和放铳风险"
                                : "按余牌、听口和放铳风险排序"};
}
} // namespace
vector<balance::Choice> balance::shortlist(const View &v,int width,unsigned sample,int fast){
    vector<Choice> rows;
    Style cs{140,60,195,345,6,-5,-4,100,40,0,0,width};
    rankRoutes(v,cs,Stage::Play,sample,nullptr,&rows,fast);
    return rows;
}
vector<training::Candidate> training::alternatives(const View &v) {
    vector<Candidate> rows;
    rankRoutes(v, Style{140, 60, 175, 20, 6, -4, -3, 90, 40, 3, 10, 2}, Stage::Play, 0, &rows);
    return rows;
}
Decision training::student(const View &v, const Style &style, bool refine, unsigned draw) {
    return rankRoutes(v, style, refine ? Stage::Refine : Stage::First, draw);
}
Decision routeAction(const View &v, const Style &style) {
    return rankRoutes(v, style, Stage::Play, 0);
}
Decision b14(const View &v) {
    constexpr Style cs{140, 60, 195, 345, 6, -5, -4, 100, 40, 0, 0, 6};
    constexpr Style sc{250, 5, 195, 0, 7, 15, 0, 18, 70, 23, 8, 34};
    return routeAction(v, v.lack.at(v.seat) < 0 ? cs : sc);
}
} // namespace mingju::regional
