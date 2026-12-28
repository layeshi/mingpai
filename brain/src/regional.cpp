#include "regional.hpp"
#include <algorithm>
#include <numeric>
#include <sstream>
#include <stdexcept>
namespace mingju::regional {
using std::to_string;
namespace {
bool groups(Counts h, bool triples) {
    for (int t = 0; t < 27; t++)
        if (h[t]) {
            if (h[t] >= 3) {
                auto rest = h;
                rest[t] -= 3;
                if (groups(rest, triples)) return true;
            }
            if (triples || t % 9 > 6 || !h[t + 1] || !h[t + 2]) return false;
            --h[t];
            --h[t + 1];
            --h[t + 2];
            return groups(h, false);
        }
    return true;
}
bool pairRank(int t) { return t % 3 == 1; }
bool has(const Counts &h, int suit) {
    for (int i = 0; i < 27; i++)
        if (i / 9 == suit && h[i]) return true;
    return false;
}
bool contains(const vector<string> &v, const string &a) {
    return std::find(v.begin(), v.end(), a) != v.end();
}
} // namespace
void appendDiscards(View &v, int missing, int restricted) {
    const bool forced = has(v.hand, missing);
    for (int i = 0; i < 27; ++i)
        if (v.hand[i] && (!forced || i / 9 == missing) && (restricted < 0 || i == restricted))
            v.legal.push_back("PLAY " + code(i));
}
int handScore(const Counts &h, const vector<Pack> &packs, int missing, bool gold) {
    bool jiang = gold && missing < 0, allOpen = jiang && packs.size() == 4;
    if (has(h, missing)) return 0;
    int mask = 0;
    bool seven = packs.empty(), triples = true;
    for (int i = 0; i < 27; i++)
        if (h[i]) {
            mask |= 1 << (i / 9);
            if (h[i] % 2) seven = false;
            jiang &= pairRank(i);
        }
    for (auto p : packs) {
        if (p.tile / 9 == missing) return 0;
        mask |= 1 << (p.tile / 9);
        if (p.type == 1) triples = false;
        jiang &= p.type != 1 && pairRank(p.tile);
        allOpen &= p.offer != 0;
    }
    bool pure = (mask & (mask - 1)) == 0, normal = false, pung = false, eye = false;
    for (int i = 0; i < 27; i++)
        if (h[i] >= 2) {
            auto rest = h;
            rest[i] -= 2;
            if (groups(rest, false)) {
                normal = true;
                eye |= pairRank(i);
                pung |= triples && groups(rest, true);
            }
        }
    if (gold && missing < 0) {
        int big = int(jiang) + int(pure && (normal || seven)) + int(seven) + int(pung) + int(allOpen && normal);
        return big ? 6 * big : int(eye);
    }
    if (!seven && !normal) return 0;
    if (missing < 0) return pure || seven || pung ? 6 : eye ? 1 : 0;
    return 1 << ((pure ? 2 : 0) + (seven || pung));
}
int points(const Counts &h, const vector<Pack> &p, int m, bool gold) {
    int n = handScore(h, p, m, gold);
    return m < 0 ? std::min(n, 6) : n;
}
int ready(Counts h, const vector<Pack> &p, int m, bool gold) {
    int best = 0;
    for (int i = 0; i < 27; i++) {
        int own = h[i];
        for (auto pack : p)
            own += pack.type == 1   ? int(std::abs(pack.tile - i) <= 1)
                   : pack.tile == i ? pack.type == 2 ? 3 : 4
                                    : 0;
        if (own >= 4) continue;
        ++h[i];
        best = std::max(best, points(h, p, m, gold));
        --h[i];
    }
    return best;
}
Table::Table(bool sichuan, const vector<int> &w, Changsha version, int dealerSeat)
    : sc(sichuan), gold(!sc && version == Changsha::Gold), dealer(dealerSeat), wall(w),
      phase(sc ? "SWAP" : "START") {
    if (dealer < 0 || dealer > 3 || (!gold && dealer)) throw std::invalid_argument("dealer");
    Counts n{};
    if (w.size() != 108) throw std::invalid_argument("wall");
    for (int t : w)
        if (t < 0 || t >= 27 || ++n[t] > 4) throw std::invalid_argument("tiles");
    if (gold)
        for (int t : w) diceState = (diceState ^ unsigned(t + 1)) * 16777619u;
    actor = dealer;
    for (int s = 0; s < 4; s++)
        for (int i = 0; i < 13; i++) {
            auto &h = hands[(dealer + s) % 4];
            ++h[wall.back()];
            wall.pop_back();
        }
    if (gold) {
        firstDraw = wall.back();
        ++hands[dealer][firstDraw];
        wall.pop_back();
    }
}
View Table::view(int s) const {
    if (done()) throw std::invalid_argument("view");
    return snapshot(s);
}
View Table::snapshot(int s) const {
    if (s < 0 || s > 3) throw std::invalid_argument("view");
    bool mine = s == actor, draw = phase == "DRAW";
    View v{s,        0,       actor,    phase,    phase, (mine || !draw) ? tile : -1,
           hands[s], visible, packs[s], {left()}, {},    {"PASS"}};
    for (int i = 0; i < 4; i++)
        if (i != s)
            for (int t = 0; t < 27; t++)
                v.visible[t] += shown[i][t];
    if (gold && phase == "START" && mine) v.tile = firstDraw;
    v.gold = gold;
    v.dealer = dealer;
    v.passedValue[s] = passedValue[s];
    for (int i = 0; i < 4; ++i) v.lockedSeats[i] = locked[i];
    v.discarded = discarded;
    v.lack = missing;
    v.retired = out;
    v.lastDiscard = lastDiscard;
    v.lastTurn = lastTurn;
    v.river = river;
    v.exchanged = exchanges[s];
    for(const auto& p:ledger)
        if(p.from==s && (p.reason=="HU"||p.reason=="ROB")) v.previousLiability+=p.amount;
    for (int i = 0; i < 4; ++i)
        for (auto p : packs[i])
            for (int j = 0; j < (p.type == 3 ? 4 : 3); ++j)
                ++v.exposed[i][p.tile + (p.type == 1 ? j - 1 : 0)];
    auto &h = v.hand;
    auto &a = v.legal;
    int m = missing[s];
    if (done()) {
        a.clear();
        return v;
    }
    if (out[s]) return v;
    if (phase == "SWAP") {
        a.clear();
        for (int i = 0; i < 27; i++)
            if (h[i])
                for (int j = i; j / 9 == i / 9; j++)
                    if (h[j] > (i == j))
                        for (int k = j; k / 9 == i / 9; k++)
                            if (h[k] > (i == k) + (j == k))
                                a.push_back("SWAP " + code(i) + " " + code(j) + " " + code(k));
        return v;
    }
    if (phase == "LACK") {
        a = {"LACK W", "LACK B", "LACK T"};
        return v;
    }
    if (phase == "START") {
        if (gold) {
            if (openingKinds(h)) a.push_back("SHOW");
            return v;
        }
        bool eye = false;
        for (int i = 0; i < 27; i++)
            eye |= h[i] && pairRank(i);
        if (!eye || *std::max_element(h.begin(), h.end()) == 4) a.push_back("SHOW");
        return v;
    }
    if (phase == "SEA") {
        if (mine) a.push_back("TAKE");
        return v;
    }
    if (phase == "BLOOM" || phase == "CANNON") {
        v.secondTile = secondTile;
        if (mine == (phase == "BLOOM")) {
            v.fan.total = offerValue(s);
            if (v.fan.total > passedValue[s]) {
                if (!goldValue(s, tile)) std::swap(v.tile, v.secondTile);
                a.push_back("HU");
            }
        }
        return v;
    }
    bool discard = phase == "DISCARD";
    if ((draw || discard) != mine) return v;
    bool forced = has(h, m);
    if (mine) a.clear();
    if (!discard && !forced && (mine || !passed[s])) {
        auto test = h;
        if (!mine) ++test[tile];
        v.fan.total = gold ? goldValue(s, tile) : points(test, packs[s], m, false);
        if (v.fan.total > passedValue[s]) a.push_back("HU");
    }
    if (mine) appendDiscards(v, m, locked[s] || seaTile >= 0 ? tile : -1);
    if (discard || phase == "ROB" || forced || (locked[s] && !gold) || left() <= 0) return v;
    auto add = [&](int t, int n) {
        auto p = packs[s];
        auto rest = h;
        rest[t] -= n;
        if (n == 1) {
            for (auto &pack : p)
                if (pack.type == 2 && pack.tile == t) pack.type = 3;
        } else
            p.push_back({3, t, gold && n == 4 ? 0 : 1});
        if (!locked[s]) a.push_back(string(sc ? "GANG " : "BU ") + code(t));
        if (!sc && (!gold || left() >= 2) && ready(rest, p, m, gold))
            a.push_back("OPEN " + code(t));
    };
    if (mine) {
        for (int i = 0; i < 27; i++)
            if (h[i] == 4 && ((!locked[s] && seaTile < 0) || i == tile)) add(i, 4);
        for (auto p : packs[s])
            if (p.type == 2 && h[p.tile] && (!locked[s] || p.tile == tile)) add(p.tile, 1);
    } else if (tile / 9 != m) {
        if (!locked[s] && h[tile] >= 2) a.push_back("PENG");
        if (h[tile] == 3) add(tile, 3);
        if (!sc && !locked[s] && s == (actor + 1) % 4)
            for (int i = tile - 1; i <= tile + 1; i++)
                if (i >= 0 && i / 9 == tile / 9 && i % 9 >= 1 && i % 9 <= 7) {
                    auto r = h;
                    ++r[tile];
                    if (--r[i - 1] >= 0 && --r[i] >= 0 && --r[i + 1] >= 0) a.push_back("CHI " + code(i));
                }
    }
    return v;
}
void Table::pay(int from, int to, int amount, const string &reason) {
    score[from] -= amount;
    score[to] += amount;
    ledger.push_back({from, to, amount, reason});
}
void Table::remove(int s, int t) {
    if (--hands[s][t] < 0) throw std::logic_error("empty tile");
    shown[s][t] = std::min(shown[s][t], hands[s][t]);
}
void Table::draw(int s, bool tail) {
    if (gold && left() == 1 && !tail && phase != "SEA") {
        phase = "SEA";
        actor = s;
        tile = -1;
        return;
    }
    if (left() <= 0) {
        if (sc) {
            Seats values{};
            for (int i = 0; i < 4; i++)
                if (!out[i]) values[i] = ready(hands[i], packs[i], missing[i]);
            for (int i = 0; i < 4; i++)
                if (!out[i] && !values[i])
                    for (int j = 0; j < 4; j++)
                        if (values[j]) pay(i, j, values[j], "CHECK");
        }
        phase = "END";
        return;
    }
    actor = s;
    phase = "DRAW";
    passed[s] = false;
    passedValue[s] = 0;
    if (gold && left() == 1) seaTile = wall.back();
    if (tail) {
        tile = wall[sc || gold ? 0 : 2];
        wall.erase(wall.begin() + (sc || gold ? 0 : 2));
    } else {
        tile = wall.back();
        wall.pop_back();
    }
    ++hands[s][tile];
}
void Table::next() {
    if (std::count(out.begin(), out.end(), true) >= 3) {
        phase = "END";
        return;
    }
    int s = actor;
    do {
        s = (s + 1) % 4;
    } while (out[s]);
    draw(s);
}
void Table::kong(int s, int t, int n, bool lock) {
    for (int j = 0; j < n; j++)
        remove(s, t);
    if (n == 1) {
        for (auto &p : packs[s])
            if (p.tile == t && p.type == 2) p.type = 3;
    } else
        packs[s].push_back({3, t, gold && n == 4 ? 0 : 1});
    visible[t] += n;
    if (sc) {
        if (n == 3)
            pay(actor, s, 2, "GANG");
        else
            for (int i = 0; i < 4; i++)
                if (i != s && !out[i]) pay(i, s, n == 4 ? 2 : 1, "GANG");
    }
    locked[s] = lock;
    if (gold && lock) openPair(s);
    else draw(s, true);
}
void Table::win(int s, bool self) {
    auto h = hands[s];
    if (!self) ++h[tile];
    int amount = points(h, packs[s], missing[s], false);
    int base = amount;
    if (!sc) {
        amount *= 1 + int(wall[0] % 9 % 4 == s) + int(wall[1] % 9 % 4 == s);
        history.push_back("BIRD " + code(wall[0]) + " " + code(wall[1]));
    }
    for (int i = 0; i < 4; i++)
        if (i != s && !out[i] && (self || i == actor)) {
            pay(i, s, amount, self ? "SELF" : phase == "ROB" ? "ROB" : "HU");
            ledger.back().birdBonus = amount - base;
            ledger.back().big = base >= (sc ? 2 : 6);
        }
    history.push_back(to_string(s) + " HU " + code(tile));
    out[s] = true;
}
void Table::advance(const Replies &r) {
    if (done()) throw std::invalid_argument("end");
    array<View, 4> views;
    for (int s = 0; s < 4; s++) {
        views[s] = view(s);
        if (!contains(views[s].legal, r[s])) throw std::invalid_argument("action " + r[s]);
    }
    if (gold && advanceGold(r, views)) return;
    if (phase == "SWAP") {
        array<Counts, 4> received{};
        for (int s = 0; s < 4; s++) {
            for (int pos : {5, 8, 11}) {
                int t = parse(r[s].substr(pos, 2));
                remove(s, t);
                ++received[(s + 1) % 4][t];
                ++exchanges[s].sent[t];
                ++exchanges[(s + 1) % 4].received[t];
            }
        }
        for (int s = 0; s < 4; s++)
            for (int i = 0; i < 27; i++)
                hands[s][i] += received[s][i];
        phase = "LACK";
        return;
    }
    if (phase == "LACK" || phase == "START") {
        for (int s = 0; s < 4; s++)
            if (sc) {
                missing[s] = int(string("WBT").find(r[s].back()));
                history.push_back(to_string(s) + " " + r[s]);
            } else if (r[s] == "SHOW") {
                shown[s] = hands[s];
                string e = to_string(s) + " SHOW";
                for (int t = 0; t < 27; t++)
                    for (int j = 0; j < hands[s][t]; j++)
                        e += " " + code(t);
                history.push_back(e);
                for (int i = 0; i < 4; i++)
                    if (i != s) pay(i, s, 1, "SHOW");
            }
        draw(0);
        return;
    }
    bool won = false;
    int selected = -1, priority = 0;
    for (int j = 1; j <= 4; j++) {
        int s = (actor + j) % 4;
        if (r[s] == "HU") {
            win(s, s == actor);
            won = true;
            if (!sc) break;
        } else {
            if (sc && contains(views[s].legal, "HU")) passed[s] = true;
            int p = r[s] == "PASS" ? 0 : r[s].find("CHI") == 0 ? 1 : 2;
            if (p > priority) {
                priority = p;
                selected = s;
            }
        }
    }
    if (won) {
        // A robbed upgrade leaves the pung intact. The offered tile has
        // left the hand exactly once, even when several players claim it.
        if (phase == "ROB") {
            remove(actor, tile);
            ++visible[tile];
        }
        if (sc)
            next();
        else
            phase = "END";
        return;
    }
    if (phase == "ROB") {
        kong(actor, tile, 1, pending == "OPEN");
        return;
    }
    if (selected < 0) {
        next();
        return;
    }
    int s = selected;
    history.push_back(to_string(s) + " " + r[s]);
    std::istringstream stream(r[s]);
    string op, x;
    stream >> op >> x;
    int t = x.empty() ? tile : parse(x);
    if (op == "PLAY") {
        remove(s, t);
        ++visible[t];
        ++discarded[s][t];
        river.tile.at(river.size++) = static_cast<uint8_t>(27 * s + t);
        lastDiscard[t] = lastTurn[s] = ++turn;
        tile = t;
        phase = "PLAY";
    } else if (op == "CHI" || op == "PENG") {
        bool chi = op == "CHI";
        bool skip = true;
        for (int j = -1; j <= 1; j++) {
            int a = chi ? t + j : t;
            if (skip && a == tile) {
                skip = false;
                continue;
            }
            remove(s, a);
            ++visible[a];
        }
        packs[s].push_back({chi ? 1 : 2, t, 1});
        actor = s;
        tile = -1;
        phase = "DISCARD";
    } else if (gold) {
        int count = s == actor ? hands[s][t] : 3;
        if (op == "OPEN") roll();
        if (count == 1 || (count == 3 && op == "OPEN")) {
            actor = s;
            pending = op;
            pendingCount = count;
            tile = t;
            phase = "ROB";
        } else kong(s, t, count, op == "OPEN");
    } else if (s == actor && hands[s][t] == 1) {
        phase = "ROB";
        tile = t;
        pending = op;
    } else
        kong(s, t, s == actor ? 4 : 3, op == "OPEN");
}
Decision choose(const View &v, int m, bool shared) {
    const auto &a = v.legal;
    if (a.size() == 1) return {a[0], "only"};
    for (string op : {"HU", "SHOW", "TAKE"})
        if (contains(a, op)) return {op, "rule"};
    if (v.phase == "SWAP" || v.phase == "LACK") {
        int best = 10000;
        string choice;
        for (auto &x : a) {
            int suit = int(string("WBT").find(x[5]));
            int value = 0;
            for (int i = 0; i < 9; i++)
                value += v.hand[suit * 9 + i] * 20;
            if (v.phase == "SWAP")
                for (int pos : {5, 8, 11}) {
                    int t = parse(x.substr(pos, 2));
                    value +=
                        v.hand[t] + (t % 9 > 0 ? v.hand[t - 1] : 0) + (t % 9 < 8 ? v.hand[t + 1] : 0);
                }
            if (value < best) {
                best = value;
                choice = x;
            }
        }
        return {choice, "short-suit"};
    }
    for (auto &x : a)
        if (x.find("GANG") == 0 || x.find("OPEN") == 0 || x.find("BU") == 0) return {x, "replacement"};
    if (contains(a, "PASS")) {
        if (contains(a, "PENG") && (m >= 0 || !pairRank(v.tile))) return {"PENG", "triplet"};
        return {"PASS", "closed"};
    }
    View plays = v;
    plays.legal.clear();
    for (auto &x : a)
        if (x.find("PLAY ") == 0) plays.legal.push_back(x);
    if (shared) return decide(plays, 2, 0);
    int best = -10000;
    string pick;
    for (auto &x : plays.legal) {
        int t = parse(x.substr(5));
        auto h = v.hand;
        --h[t];
        int value = 100 * ready(h, v.packs, m, v.gold) - h[t] * (m < 0 && pairRank(t) ? 9 : 5);
        for (int i : {-2, -1, 1, 2})
            if (t + i >= 0 && (t + i) / 9 == t / 9) value -= h[t + i] * (3 - std::abs(i));
        if (m >= 0) value += v.visible[t];
        if (value > best) {
            best = value;
            pick = x;
        }
    }
    return {pick, (m < 0 ? "cs-eye=" : "sc-clear=") + to_string(best)};
}
} // namespace mingju::regional
