// Private, stateless desktop bridge. Replay committed replies, then resolve at
// most one new decision. Neither replay nor opening a table runs a strategy.
#include "attack.hpp"
#include "b12.hpp"
#include "b13.hpp"
#include "b14.hpp"
#include "b15_sichuan.hpp"
#include "cs_v2/policy.hpp"
#include "regional.hpp"
#include <chrono>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>

using namespace mingju;
using namespace mingju::mcr;
using namespace std;

namespace {
Replies row() {
    string line;
    getline(cin, line);
    istringstream in(line);
    Replies r;
    for (auto &a : r)
        if (!getline(in, a, '\t') || a.empty()) throw invalid_argument("missing reply");
    if (!in.eof()) throw invalid_argument("extra reply");
    return r;
}

string counts(const Counts &h) {
    string result;
    for (int i = 0; i < 27; ++i) result += char('0' + h[i]);
    return result;
}

void player(const regional::Table &t, int s) {
    auto v = t.snapshot(s);
    cout << R"({"hand":)" << quoted(counts(v.hand)) << R"(,"shown":)" << quoted(counts(t.revealed(s)))
         << R"(,"seen":)" << quoted(counts(v.visible)) << R"(,"tile":)" << v.tile
         << R"(,"lack":)" << t.lack(s) << R"(,"out":)" << t.retired(s)
         << R"(,"score":)" << t.scores()[s] << R"(,"packs":[)";
    for (size_t i = 0; i < v.packs.size(); ++i) {
        auto p = v.packs[i];
        cout << (i ? ",[" : "[") << p.type << ',' << p.tile << ']';
    }
    cout << R"(],"legal":[)";
    for (size_t i = 0; i < v.legal.size(); ++i) cout << (i ? "," : "") << quoted(v.legal[i]);
    cout << "]}";
}
} // namespace

void live_table() {
    string rule, mode, line;
    int n;
    if (!(cin >> rule >> mode >> n) || (rule != "cs" && rule != "cs-v2" && rule != "sc") || n < 0 || n > 350)
        throw invalid_argument("bad game");
    vector<int> wall(108);
    for (auto &t : wall)
        if (!(cin >> t)) throw invalid_argument("wall");
    getline(cin, line);
    regional::Table table(rule == "sc", wall, rule == "cs-v2" ? regional::Changsha::Gold : regional::Changsha::Legacy);
    for (int i = 0; i < n; ++i) table.advance(row());
    size_t past = table.events().size();
    cout << R"({"version":)" << quoted(rule == "cs-v2" ? rule : rule + "-v1") << R"(,"decisions":[)";
    if (mode == "step" || mode == "hint") {
        auto r = row();
        for (int s = 0; s < 4; ++s) {
            auto v = table.view(s);
            string policy = r[s];
            Decision d{policy, ""};
            auto start = chrono::steady_clock::now();
            if (policy == "@base")
                d = regional::choose(v, v.lack[s]);
            else if (policy == "@CS2") {
                if (rule != "cs-v2") throw invalid_argument("CS2 requires cs-v2");
                d = regional::gold::play(v);
            }
            else if (policy == "@B15" && rule == "sc")
                d = regional::b15Sichuan(v);
            else if (policy == "@B14")
                d = regional::b14(v);
            else if (policy == "@B13")
                d = regional::b13(v);
            else if (policy == "@B12")
                d = regional::b12(v);
            else if (policy == "@B10" || policy == "@B11")
                d = attack(v, false, v.lack[s], policy == "@B11");
            auto us = chrono::duration_cast<chrono::microseconds>(chrono::steady_clock::now() - start);
            r[s] = d.action;
            cout << (s ? ",[" : "[") << quoted(d.action) << ',' << quoted(d.reason) << ',' << us.count() << ']';
        }
        if (mode == "step") table.advance(r);
    }
    auto v = table.snapshot(0);
    cout << R"(],"phase":)" << quoted(v.phase) << R"(,"actor":)" << v.actor
         << R"(,"left":)" << v.left[0] << R"(,"players":[)";
    for (int s = 0; s < 4; ++s) {
        if (s) cout << ',';
        player(table, s);
    }
    cout << R"(],"events":[)";
    for (auto i = past; i < table.events().size(); ++i)
        cout << (i == past ? "" : ",") << quoted(table.events()[i]);
    cout << R"(],"ledger":[)";
    bool first = true;
    for (const auto &p : table.transfers()) {
        cout << (first ? "[" : ",[") << p.from << ',' << p.to << ',' << p.amount << ',' << quoted(p.reason) << ']';
        first = false;
    }
    cout << "]}\n";
}
