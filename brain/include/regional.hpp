#pragma once
#include "mcr.hpp"
namespace mingju::regional {
using namespace mcr;
enum class Changsha { Legacy, Gold };
int openingKinds(const Counts &);
// points returns a policy tier. handScore also counts overlapping big hands.
int handScore(const Counts &, const vector<Pack> &, int missing, bool gold = true);
int points(const Counts &, const vector<Pack> &, int missing, bool gold = true);
int ready(Counts, const vector<Pack> &, int missing, bool gold = true);
// Append legal PLAY actions, optionally restricted to a single drawn tile.
void appendDiscards(View &, int missing, int restricted = -1);
Decision choose(const View &, int missing, bool shared = false);
struct Transfer {
    int from, to, amount;
    string reason;
    int birdBonus = 0;
    bool big = false;
    int beforeBirds() const { return amount - birdBonus; }
};
class Table {
    bool sc, gold;
    int dealer, seaPasses = 0, seaTile = -1;
    int firstDraw = -1;
    bool firstDiscard = false;
    int die = 0, secondTile = -1, pendingCount = 0;
    uint32_t diceState = 2166136261u;
    Seats passedValue{};
    void startGold(const Replies &);
    void roll();
    void openPair(int);
    int goldValue(int, int) const;
    int offerValue(int) const;
    bool advanceGold(const Replies &, const array<View, 4> &);
    void settleGold(const Replies &, const array<View, 4> &);
    void finishGold(const vector<int> &);
    void goldPayment(int, int, int, const string &);
    vector<int> wall;
    array<Counts, 4> hands{}, shown{}, discarded{};
    array<vector<Pack>, 4> packs;
    array<bool, 4> out{}, locked{}, passed{};
    Seats missing{{-1, -1, -1, -1}}, score{};
    Counts visible{}, lastDiscard{};
    Seats lastTurn{};
    int turn = 0;
    RegionalRiver river{};
    array<Exchange,4> exchanges{};
    string phase, pending;
    int actor = 0, tile = -1;
    vector<Transfer> ledger;
    vector<string> history;
    void pay(int, int, int, const string &);
    void draw(int, bool = false);
    void remove(int, int);
    void kong(int, int, int, bool);
    void win(int, bool);
    void next();
    int left() const { return int(wall.size()) - (sc || gold ? 0 : 2); }

  public:
    Table(bool sichuan, const vector<int> &, Changsha = Changsha::Gold, int dealerSeat = 0);
    bool isGold() const { return gold; }
    int nextDealer() const;
    // Desktop simulations are constructed from an observation and a hypothetical allocation only.
    static Table simulatedChangsha(const View &, const array<array<int,27>,4> &, const vector<int> &);
    View view(int) const;
    View snapshot(int) const;
    const Counts &revealed(int seat) const { return shown.at(seat); }
    void advance(const Replies &);
    bool done() const { return phase == "END"; }
    int lack(int s) const { return missing.at(s); }
    bool retired(int s) const { return out.at(s); }
    const Seats &scores() const { return score; }
    const auto &transfers() const { return ledger; }
    const auto &events() const { return history; }
};
} // namespace mingju::regional
