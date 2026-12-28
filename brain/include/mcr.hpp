#pragma once
#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace mingju::mcr {
using std::array;
using std::string;
using std::vector;
using Counts = array<int, 34>;
using Seats = array<int, 4>;
using Replies = array<string, 4>;
int parse(const string &code);
string code(int tile);
string local(int tile);
struct Pack {
    int type, tile, offer; // 1 chow, 2 pung, 3 kong. offer 0 = concealed
};
struct Fan {
    int total = -4;
    string details;
};
// Public discards in play order, including tiles subsequently claimed.
// Each entry is 27 * seat + tile. No draw or wall identity is recorded.
struct RegionalRiver {
    array<uint8_t,108> tile{};
    int size=0;
};
struct Exchange {
    array<uint8_t,27> sent{}, received{};
};
struct View {
    int seat, wind, actor;
    string phase, request;
    int tile; // -1 if hidden
    Counts hand, visible;
    vector<Pack> packs;
    Seats left;
    Fan fan;
    vector<string> legal;
    array<Counts,4> discarded{}, exposed{};
    Seats lack{{-1,-1,-1,-1}};
    array<bool,4> retired{};
    // Public discard order, including discards claimed by another seat. Zero = never.
    Counts lastDiscard{};
    Seats lastTurn{};
    RegionalRiver river{};
    bool gold = false;
    Seats lockedSeats{}, passedValue{};
    int dealer = 0, secondTile = -1;
    int previousLiability=0; // own settled discard/rob payments, excluding self draws
    Exchange exchanged{}; // only this player’s own exchange
};
struct Decision {
    string action, reason;
};
Decision decide(const View &, int policy, uint32_t random);
Fan evaluate(Counts standing, const vector<Pack> &, int win, int seat, int wind, bool self, bool fourth,
             bool kong, bool last);
struct Result {
    Seats scores{};
    int winner = -1, payer = -1;
    bool robbed = false;
    Fan fan{0, ""};
};
class Table {
    array<vector<int>, 4> walls_;
    array<Counts, 4> hands_{};
    array<vector<Pack>, 4> packs_;
    Counts visible_{}, rivers_{};
    Replies deal_;
    array<Counts,4> discarded_{};
    int wind_, actor_ = 0, tile_ = -1, middle_ = -1;
    bool replacement_ = false, hidden_ = false;
    string phase_ = "INIT";
    Result result_;
    void draw(int seat, bool replacement);
    void settle(int seat, const Fan &);
    void apply(int seat, const string &);
    void invariant() const;

  public:
    Table(const vector<int> &wall, int wind);
    View view(int seat) const;
    void advance(const Replies &);
    const Result &result() const { return result_; }
    bool done() const { return phase_ == "HU" || phase_ == "HUANG"; }
    const string &phase() const { return phase_; }
    int actor() const { return actor_; }
    int tile() const { return tile_; }
    Seats remaining() const;
};
} // namespace mingju::mcr
