// Training profile cs-v2. See docs/mahjong-brain/12-changsha-training-rules.md.
#include "regional.hpp"
#include <algorithm>
#include <stdexcept>

namespace mingju::regional {
using std::to_string;

int openingKinds(const Counts &h) {
    bool four = false, noJiang = true, tripleSuit = false;
    int triples = 0, suits = 0;
    for (int t = 0; t < 27; ++t) {
        if (!h[t]) continue;
        suits |= 1 << (t / 9);
        four |= h[t] == 4;
        triples += h[t] >= 3;
        noJiang &= t % 3 != 1;
        if (t < 9) tripleSuit |= h[t] >= 2 && h[t + 9] >= 2 && h[t + 18] >= 2;
    }
    return four + noJiang + (suits != 7) + (triples >= 2) + tripleSuit;
}

void Table::goldPayment(int from, int to, int value, const string &reason) {
    bool withDealer = from == dealer || to == dealer;
    bool big = value >= 6;
    int amount = value + int(withDealer);
    if (!big && (reason == "SHOW" || reason == "SELF")) ++amount;
    pay(from, to, amount, reason);
    ledger.back().big = big;
}

void Table::startGold(const Replies &r) {
    for (int s = 0; s < 4; ++s) {
        if (r[s] != "SHOW") continue;
        shown[s] = hands[s];
        string event = to_string(s) + " SHOW";
        for (int t = 0; t < 27; ++t)
            for (int j = 0; j < hands[s][t]; ++j)
                event += " " + code(t);
        history.push_back(event);
        // Book the unmultiplied transfers now. Birds are not known until the end.
        for (int n = openingKinds(hands[s]); n > 0; --n)
            for (int i = 0; i < 4; ++i)
                if (i != s) goldPayment(i, s, 1, "SHOW");
    }
    actor = dealer;
    phase = "DRAW";
    tile = firstDraw;
}

// The judge alone has this stream. Copying the table for a counterfactual
// keeps the same dice. Only a committed OPEN publishes a roll.
void Table::roll() {
    diceState = diceState * 1664525u + 1013904223u;
    die = 1 + int((uint64_t(diceState) * std::min(6, left() / 2)) >> 32);
    history.push_back("DICE " + to_string(die));
}

void Table::openPair(int s) {
    int i = 2 * (die - 1);
    tile = wall.at(i);
    secondTile = wall.at(i + 1);
    wall.erase(wall.begin() + i, wall.begin() + i + 2);
    ++visible[tile];
    ++visible[secondTile];
    actor = s;
    passedValue[s] = 0;
    phase = "BLOOM";
    history.push_back(to_string(s) + " PAIR " + code(tile) + " " + code(secondTile));
}

int Table::goldValue(int s, int t) const {
    auto h = hands[s];
    if (phase != "DRAW") ++h[t];
    int value = handScore(h, packs[s], -1);
    if (!value) return 0;
    // Special methods upgrade a legal hand, never legalize a bad small eye.
    if (phase == "PLAY" && turn == 1 && actor == dealer && firstDiscard) return 6;
    bool special =
        phase == "BLOOM" || phase == "CANNON" || (phase == "ROB" && pending == "OPEN") || seaTile >= 0;
    return special ? (value == 1 ? 6 : value + 6) : value;
}

int Table::offerValue(int s) const { return goldValue(s, tile) + goldValue(s, secondTile); }

void Table::finishGold(const vector<int> &birds) {
    string event = "BIRD";
    for (int t : birds)
        event += " " + code(t);
    if (!birds.empty()) history.push_back(event);
    // Every payer has its own multiplier, including opening awards.
    for (auto &p : ledger) {
        int multiplier = 1;
        for (int t : birds) {
            int hit = (dealer + t % 9) % 4;
            if (hit == p.from || hit == p.to) multiplier *= 2;
        }
        int extra = !p.big && (p.reason == "SHOW" || p.reason == "SELF");
        p.birdBonus = (p.amount - extra) * (multiplier - 1);
        p.amount += p.birdBonus;
        score[p.from] -= p.birdBonus;
        score[p.to] += p.birdBonus;
    }
    phase = "END";
}

void Table::settleGold(const Replies &r, const array<View, 4> &views) {
    if (phase == "ROB" && pendingCount == 1) {
        remove(actor, tile);
        ++visible[tile];
    }
    for (int s = 0; s < 4; ++s) {
        if (r[s] != "HU") continue;
        bool self = actor == s;
        for (int i = 0; i < 4; ++i)
            if (i != s && (self || i == actor))
                goldPayment(i, s, views[s].fan.total, self ? "SELF" : phase == "ROB" ? "ROB" : "HU");
        history.push_back(to_string(s) + " HU " + code(views[s].tile));
        out[s] = true;
    }
    vector<int> birds;
    if (seaTile >= 0)
        birds.push_back(seaTile);
    else
        for (int i = 0; i < std::min(2, left()); ++i)
            birds.push_back(wall[wall.size() - 1 - i]);
    finishGold(birds);
}

int Table::nextDealer() const {
    if (!gold || !done()) throw std::logic_error("requires finished cs-v2");
    vector<int> winners;
    for (int s = 0; s < 4; ++s)
        if (out[s]) winners.push_back(s);
    return winners.empty() ? 0 : winners[diceState % winners.size()];
}

// Return false to continue into the shared discard / meld resolver.
bool Table::advanceGold(const Replies &r, const array<View, 4> &views) {
    if (phase == "START") {
        startGold(r);
        return true;
    }
    if (phase == "SEA") {
        if (r[actor] == "TAKE")
            draw(actor);
        else if (++seaPasses == 4)
            phase = "END";
        else
            actor = (actor + 1) % 4;
        return true;
    }
    if (std::find(r.begin(), r.end(), "HU") != r.end()) {
        settleGold(r, views);
        return true;
    }
    if (phase == "BLOOM") {
        if (views[actor].fan.total > 0) {
            // The other seats can only take the pair if the declarer cannot win.
            passedValue[actor] = views[actor].fan.total;
            secondTile = -1;
            next();
        } else
            phase = "CANNON";
        return true;
    }
    for (int i = 0; i < 4; ++i)
        if (i != actor || phase == "DRAW") passedValue[i] = std::max(passedValue[i], views[i].fan.total);
    if (phase == "ROB") {
        kong(actor, tile, pendingCount, pending == "OPEN");
        return true;
    }
    if (phase == "CANNON") {
        secondTile = -1;
        next();
        return true;
    }
    if (phase == "DRAW" && turn == 0) firstDiscard = r[actor].find("PLAY ") == 0 && packs[actor].empty();
    return false;
}
} // namespace mingju::regional
