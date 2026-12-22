#include "mcr.hpp"
#include "fan_calculator.h"
#include <algorithm>
#include <numeric>
#include <sstream>
#include <stdexcept>

namespace mingju::mcr {
using std::to_string;
static void require(bool ok, const string &msg) {
    if (!ok) throw std::invalid_argument(msg);
}
string code(int t) {
    require(t >= 0 && t < 34, "tile index");
    if (t >= 31) return "J" + to_string(t - 30);
    return string(1, "WBTF"[t / 9]) + to_string(t % 9 + 1);
}
int parse(const string &s) {
    static const string suits = "WBTFJ";
    auto n = s.size() == 2 ? suits.find(s[0]) : string::npos;
    require(n != string::npos && s[1] >= '1' && s[1] <= "99943"[n], "bad tile " + s);
    return (n == 4 ? 31 : int(n) * 9) + s[1] - '1';
}
string local(int t) {
    require(t >= 0 && t < 34, "tile index");
    if (t >= 27) return string(1, "ESWNRGH"[t - 27]);
    return string(1, "wpb"[t / 9]) + to_string(t % 9 + 1);
}
static mahjong::tile_t native(int t) {
    require(t >= 0 && t < 34, "tile index");
    return mahjong::make_tile("1324"[t / 9] - '0', t % 9 + 1);
}
Fan evaluate(Counts h, const vector<Pack> &packs, int win, int seat, int wind, bool self, bool fourth,
             bool kong, bool last) {
    require(packs.size() <= 4 && seat >= 0 && seat < 4 && wind >= 0 && wind < 4, "fan context");
    mahjong::calculate_param_t args{};
    auto &hand = args.hand_tiles;
    for (int t = 0; t < 34; t++) {
        require(h[t] >= 0 && h[t] <= 4 && hand.tile_count + h[t] <= 13, "standing count");
        for (int k = 0; k < h[t]; k++)
            hand.standing_tiles[hand.tile_count++] = native(t);
    }
    require(hand.tile_count + 3 * packs.size() == 13, "hand size");
    for (auto p : packs) {
        require(p.type >= 1 && p.type <= 3 && p.offer >= 0 && p.offer <= 3 &&
                    (p.type == 3 || p.offer) &&
                    (p.type != 1 || (p.tile < 27 && p.tile % 9 >= 1 && p.tile % 9 <= 7)),
                "pack");
        hand.fixed_packs[hand.pack_count++] = mahjong::make_pack(p.offer, p.type, native(p.tile));
    }
    args.win_tile = native(win);
    args.seat_wind = mahjong::wind_t(seat);
    args.prevalent_wind = mahjong::wind_t(wind);
    args.win_flag = (self ? WIN_FLAG_SELF_DRAWN : 0) | (fourth ? WIN_FLAG_LAST_TILE : 0) |
                    (kong ? WIN_FLAG_KONG_INVOLVED : 0) | (last ? WIN_FLAG_WALL_LAST : 0);
    mahjong::fan_table_t fans{};
    Fan result;
    result.total = mahjong::calculate_fan(&args, &fans);
    for (int i = 0; i < mahjong::FAN_TABLE_SIZE; i++)
        if (fans[i]) {
            if (!result.details.empty()) result.details += ";";
            // Use the competition's vocabulary for the three single waits.
            string name = i == mahjong::EDGE_WAIT     ? "边张"
                          : i == mahjong::CLOSED_WAIT ? "嵌张"
                          : i == mahjong::SINGLE_WAIT ? "单钓将"
                                                      : mahjong::fan_name[i];
            result.details +=
                name + "," + to_string(mahjong::fan_value_table[i]) + "," + to_string(fans[i]);
        }
    return result;
}

Table::Table(const vector<int> &wall, int wind) : wind_(wind) {
    require(wall.size() == 136 && wind >= 0 && wind < 4, "wall or wind");
    Counts counts{};
    for (int i = 0; i < 136; i++) {
        int t = wall[i];
        require(t >= 0 && t < 34 && ++counts[t] <= 4, "wall tiles");
        walls_[i / 34].push_back(t);
    }
    for (int s = 0; s < 4; s++) {
        deal_[s] = "1 0 0 0 0";
        for (int i = 0; i < 13; i++) {
            int t = walls_[s].back();
            walls_[s].pop_back();
            ++hands_[s][t];
            deal_[s] += " " + code(t);
        }
    }
    invariant();
}
Seats Table::remaining() const {
    Seats left{};
    for (int i = 0; i < 4; i++)
        left[i] = int(walls_[i].size());
    return left;
}
void Table::draw(int seat, bool replacement) {
    actor_ = seat;
    replacement_ = replacement;
    if (walls_[seat].empty()) {
        phase_ = "HUANG";
        tile_ = -1;
        return;
    }
    phase_ = "DRAW";
    tile_ = walls_[seat].back();
    walls_[seat].pop_back();
    ++hands_[seat][tile_];
}

static void discards(vector<string> &actions, const Counts &hand, const string &prefix) {
    for (int t = 0; t < 34; t++)
        if (hand[t]) actions.push_back(prefix + " " + code(t));
}
View Table::view(int s) const {
    require(s >= 0 && s < 4 && !done(), "invalid view");
    bool mine = s == actor_, draw = phase_ == "DRAW", rob = phase_ == "BUGANG";
    bool secret = !mine && (draw || (phase_ == "GANG" && hidden_));
    View v{s,         wind_,    actor_,    phase_,      "", secret ? -1 : tile_,
           hands_[s], visible_, packs_[s], remaining(), {}, {"PASS"}};
    v.discarded=discarded_;
    for(int i=0;i<4;i++)
        for(auto p:packs_[i]) if(p.offer || i==s)
            for(int j=0;j<(p.type==3?4:3);j++)
                ++v.exposed[i][p.tile+(p.type==1?j-1:0)];
    if (phase_ == "INIT") {
        v.request = "0 " + to_string(s) + " " + to_string(wind_);
        v.hand = {};
        v.fan.total = 0;
        return v;
    }
    if (phase_ == "DEAL") {
        v.request = deal_[s];
        return v;
    }
    v.request = "3 " + to_string(actor_) + " " + phase_;
    if (phase_ == "GANG") return v;
    if (draw) {
        if (!mine) return v;
        v.request = "2 " + code(tile_);
    } else {
        if (phase_ == "CHI") v.request += " " + code(middle_);
        v.request += " " + code(tile_);
        ++v.visible[tile_];
        if (mine) return v;
    }
    auto standing = v.hand;
    if (draw) --standing[tile_];
    const bool last = v.left[(actor_ + 1) % 4] == 0;
    v.fan = evaluate(standing, v.packs, tile_, s, wind_, draw, visible_[tile_] == 3,
                     rob || (draw && replacement_), last);
    auto &a = v.legal;
    if (draw) a.clear();
    if (v.fan.total >= 8) a.push_back("HU");
    if (draw) {
        discards(a, v.hand, "PLAY");
        if (!last && v.left[s]) {
            for (int t = 0; t < 34; t++)
                if (v.hand[t] == 4) a.push_back("GANG " + code(t));
            for (auto p : v.packs)
                if (p.type == 2 && v.hand[p.tile]) a.push_back("BUGANG " + code(p.tile));
        }
    } else if (!rob && !last) {
        if (v.hand[tile_] == 3 && v.left[s]) a.push_back("GANG");
        if (v.hand[tile_] >= 2) {
            auto after = v.hand;
            after[tile_] -= 2;
            discards(a, after, "PENG");
        }
        if (s == (actor_ + 1) % 4 && tile_ < 27) {
            for (int m = tile_ - 1; m <= tile_ + 1; m++) {
                if (m < 0 || m / 9 != tile_ / 9 || m % 9 < 1 || m % 9 > 7) continue;
                auto after = v.hand;
                ++after[tile_];
                if (--after[m - 1] >= 0 && --after[m] >= 0 && --after[m + 1] >= 0)
                    discards(a, after, "CHI " + code(m));
            }
        }
    }
    return v;
}

void Table::settle(int s, const Fan &f) {
    result_.winner = s;
    result_.payer = s == actor_ ? -1 : actor_;
    result_.robbed = phase_ == "BUGANG";
    result_.fan = f;
    for (int i = 0; i < 4; i++)
        if (i != s) {
            int amount = 8 + ((s == actor_ || i == actor_) ? f.total : 0);
            result_.scores[i] -= amount;
            result_.scores[s] += amount;
        }
    phase_ = "HU";
}
void Table::apply(int s, const string &action) {
    auto &h = hands_[s];
    auto &packs = packs_[s];
    std::istringstream in(action);
    string op, x, y;
    in >> op >> x >> y;
    if (op == "GANG") {
        hidden_ = !x.empty();
        if (hidden_) tile_ = parse(x);
        h[tile_] -= hidden_ ? 4 : 3;
        if (!hidden_) visible_[tile_] += 4;
        packs.push_back({3, tile_, (actor_ + 4 - s) % 4});
    } else if (op == "BUGANG") {
        // Keep the fourth tile pending until all three opponents pass.
        tile_ = parse(x);
        --h[tile_];
    } else {
        if (op == "CHI") {
            middle_ = parse(x);
            ++h[tile_];
            for (int t = middle_ - 1; t <= middle_ + 1; t++) {
                --h[t];
                ++visible_[t];
            }
            packs.push_back({1, middle_, tile_ - middle_ + 2});
        } else if (op == "PENG") {
            h[tile_] -= 2;
            visible_[tile_] += 3;
            packs.push_back({2, tile_, (actor_ + 4 - s) % 4});
        }
        tile_ = parse(op == "CHI" ? y : x);
        --h[tile_];
        ++discarded_[s][tile_];
    }
    actor_ = s;
    phase_ = op;
}
void Table::advance(const Replies &replies) {
    require(!done(), "game over");
    int selected = -1, priority = 0;
    // Validate the whole batch before mutating anything. Nearest seat wins ties.
    for (int i = 1; i <= 4; i++) {
        int s = (actor_ + i) % 4;
        auto v = view(s);
        auto &a = replies[s];
        require(std::find(v.legal.begin(), v.legal.end(), a) != v.legal.end(),
                "illegal " + to_string(s) + " " + a);
        int rank = a == "HU" ? 3 : a == "PASS" ? 0 : a.substr(0, 3) == "CHI" ? 1 : 2;
        if (rank > priority) {
            priority = rank;
            selected = s;
        }
    }
    if (priority == 3) {
        settle(selected, view(selected).fan);
        return;
    }
    if (selected != -1)
        apply(selected, replies[selected]);
    else if (phase_ == "INIT")
        phase_ = "DEAL";
    else if (phase_ == "DEAL")
        draw(0, false);
    else if (phase_ == "BUGANG" || phase_ == "GANG") {
        if (phase_ == "BUGANG") {
            for (auto &p : packs_[actor_])
                if (p.type == 2 && p.tile == tile_) p.type = 3;
            ++visible_[tile_];
        }
        draw(actor_, true);
    } else {
        ++rivers_[tile_];
        ++visible_[tile_];
        draw((actor_ + 1) % 4, false);
    }
    invariant();
}

void Table::invariant() const {
    Counts total = rivers_, shown = rivers_;
    if (phase_ == "PLAY" || phase_ == "CHI" || phase_ == "PENG" || phase_ == "BUGANG") ++total[tile_];
    for (int s = 0; s < 4; s++) {
        auto &h = hands_[s];
        require(std::accumulate(h.begin(), h.end(), 0) + 3 * int(packs_[s].size()) ==
                    13 + (phase_ == "DRAW" && actor_ == s),
                "hand conservation");
        for (int t : walls_[s])
            ++total[t];
        for (int t = 0; t < 34; t++) {
            require(h[t] >= 0, "negative hand");
            total[t] += h[t];
        }
        for (auto p : packs_[s])
            for (int i = 0; i < (p.type == 3 ? 4 : 3); i++) {
                int t = p.tile + (p.type == 1 ? i - 1 : 0);
                ++total[t];
                if (p.offer) ++shown[t];
            }
    }
    require(shown == visible_ && std::all_of(total.begin(), total.end(), [](int n) { return n == 4; }),
            "tile conservation");
}
} // namespace mingju::mcr
