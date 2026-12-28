#include "mingju.hpp"
#include "shape.hpp"
#include "regional.hpp"
#include "mcr.hpp"
#include <algorithm>
#include <charconv>
#include <map>
#include <set>
#include <sstream>
#include <vector>

namespace mingju {
namespace {
using Words = std::vector<std::string>;
const std::string honors = "ESWNRGH";
const std::string suits = "wpb";

Words split(const std::string& line) {
    std::istringstream input(line);
    Words words;
    for (std::string w; input >> w;) words.push_back(w);
    return words;
}
int number(const std::string& s) {
    int n = 0;
    auto end = s.data() + s.size();
    auto r = std::from_chars(s.data(), end, n);
    return r.ec == std::errc{} && r.ptr == end && n >= 0 ? n : -1;
}
int tile(const std::string& s, bool local) {
    if (!local && s.size() == 1 && honors.find(s[0]) != std::string::npos)
        return 27 + int(honors.find(s[0]));
    if (s.size() != 2 || s[1] < '1' || s[1] > '9') return -1;
    auto color = suits.find(s[0]);
    return color == std::string::npos ? -1 : int(color) * 9 + s[1] - '1';
}
}

std::string label(int t) {
    if (t >= 27) return honors.substr(t - 27, 1);
    return suits.substr(t / 9, 1) + std::to_string(t % 9 + 1);
}

std::string analyze(std::string_view snapshot) {
    if (snapshot.size() > 16384) return "error oversize";
    std::istringstream in{std::string(snapshot)};
    std::string line;
    std::getline(in, line);
    auto header = split(line);
    if (header.size() != 7 && !(header.size()==8 && header[0]=="mcr-v1")) return "error header";
    const auto& rule = header[0];
    const bool local = rule == "cs-v1" || rule == "cs-v2" || rule == "sc-v1";
    if (!local && rule != "basic-v1" && rule != "mcr-v1") return "error rule";
    for (int i = 1; i <= 3; ++i)
        if (number(header[i]) < 1) return "error version";
    const int me = number(header[4]);
    if (me < 0 || me > 3) return "error seat";
    bool discard = header[5] == "discard";
    if (!discard && header[5] != "draw") return "error phase";
    if (rule == "sc-v1") {
        if (header[6] == "?") return "confirm missing-suit";
        if (header[6].size() != 1 || suits.find(header[6]) == std::string::npos)
            return "error missing-suit";
    } else if (header[6] != "-") return "error missing-suit";

    if (!std::getline(in, line)) return "error hand";
    auto cards = split(line);
    if (cards.empty() || cards[0] != "hand" || cards.size() != (discard ? 15u : 14u))
        return "error hand-size";
    Counts hand{};
    for (size_t i = 1; i < cards.size(); ++i) {
        if (cards[i] == "?") return "confirm hand";
        int t = tile(cards[i], local);
        if (t < 0) return "error tile";
        if (++hand[t] > 4) return "error fifth-copy";
    }

    Counts known = hand;
    std::map<int, Words> events;
    std::set<int> claimed;
    while (std::getline(in, line)) {
        auto e = split(line);
        if (e.empty()) continue;
        if (e.size() < 4) return "error event";
        int id = number(e[0]), seat = number(e[1]);
        if (id < 1 || seat < 0 || seat > 3) return "error event";
        if (events.count(id)) {
            if (events.at(id) != e) return "error conflicting-id";
            continue;
        }
        if (!events.empty() && events.rbegin()->first > id) return "error order";
        const auto& action = e[2];
        if (action == "?") return "confirm public";
        if (action == "out") {
            if (e.size() != 4) return "error event";
            if (e[3] == "?") return "confirm public";
            int t = tile(e[3], local);
            if (t < 0) return "error tile";
            if (++known[t] > 4) return "error fifth-copy";
        } else if (action == "pon" || action == "chi" || action == "kong") {
            // Only exposed calls by other seats. The called tile was counted on discard.
            if (seat == me) return "error open-hand";
            if (e.size() != (action == "kong" ? 7u : 6u)) return "error event";
            const int ref = number(e[3]);
            if (!events.count(ref) || events.at(ref)[2] != "out" || !claimed.insert(ref).second)
                return "error claim";
            const auto& source = events.at(ref);
            int from = number(source[1]);
            if (from == seat) return "error claim";
            std::vector<int> group{tile(source[3], local)};
            for (size_t i = 4; i < e.size(); ++i) {
                if (e[i] == "?") return "confirm public";
                int t = tile(e[i], local);
                if (t < 0) return "error tile";
                if (++known[t] > 4) return "error fifth-copy";
                group.push_back(t);
            }
            std::sort(group.begin(), group.end());
            if (action == "chi") {
                if (rule == "sc-v1" || (from + 1) % 4 != seat || group[2] >= 27 ||
                    group[0]/9 != group[2]/9 || group[0]+1 != group[1] || group[1]+1 != group[2])
                    return "error claim";
            } else if (group.front() != group.back()) return "error claim";
        } else return "error action";
        events.emplace(id, e);
    }
    if (rule == "mcr-v1") {
        if (header.size()==7) return "confirm wind";
        const int wind=number(header[7]);
        if (wind<0 || wind>3) return "error wind";
        // For a closed draw snapshot the last entered tile is the draw.
        if(discard){
            int win=tile(cards.back(),false);
            auto standing=hand; --standing[win];
            auto fan=mcr::evaluate(standing,{},win,me,wind,true,known[win]-hand[win]==3,false,false);
            if(fan.total>=8)return "win mcr-v1 "+std::to_string(fan.total);
        }
        // A confirmed mid-round closed hand. Compare immediate wins only.
        std::ostringstream out;
        out<<"mcr-v1 minimum=8";
        for(int d=discard?0:-1;d<(discard?34:0);d++) {
            auto after=hand;
            if(d>=0 && !after[d]) continue;
            if(d>=0) --after[d];
            for(int t=0;t<34;t++) {
                if(after[t]==4 || known[t]==4) continue;
                bool fourth=known[t]-after[t]==3;
                auto ron=mcr::evaluate(after,{},t,me,wind,false,fourth,false,false);
                auto draw=mcr::evaluate(after,{},t,me,wind,true,fourth,false,false);
                if(ron.total<0 && draw.total<0) continue;
                out<<"\n"<<(d<0?"draw":label(d))<<" "<<label(t)<<" unseen="<<4-known[t]
                   <<" ron="<<ron.total<<" self="<<draw.total
                   <<" legal="<<(ron.total>=8?"Y":"N")<<(draw.total>=8?"Y":"N");
            }
        }
        return out.str();
    }
    if (local) {
        int missing=rule=="sc-v1"?int(suits.find(header[6])):-1;
        if(discard&&regional::points(hand,{},missing,rule == "cs-v2"))return "win "+rule;
        bool forced=false;
        for(int t=0;t<27;t++)forced|=hand[t]&&t/9==missing;
        std::ostringstream out;out<<rule;
        for(int d=discard?0:-1;d<(discard?27:0);d++){
            auto h=hand;
            if(d>=0&&(!h[d]||(forced&&d/9!=missing)))continue;
            if(d>=0)--h[d];
            out<<"\n"<<(d<0?"draw":label(d));
            for(int t=0;t<27;t++)if(known[t]<4){
                ++h[t];if(regional::points(h,{},missing,rule == "cs-v2"))out<<" "<<label(t)<<"="<<4-known[t];--h[t];
            }
        }
        return out.str();
    }
    return Shape{}.report(hand, known, discard);
}
}
