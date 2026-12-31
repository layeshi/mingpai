// Private judge process. Each request is answered with decision snapshots BEFORE
// the coordinator can supply the four recorded (or simulated) responses.
#include "attack.hpp"
#include "b12.hpp"
#include "b13.hpp"
#include "b14.hpp"
#include "b15_sichuan.hpp"
#include "cs_v2/policy.hpp"
#include "regional.hpp"
#include <chrono>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
using namespace mingju;
using namespace mingju::mcr;
using namespace std;

namespace {
void check(bool value) {
    if (!value)
        throw invalid_argument("invalid regional input");
}
string counts(const Counts &values) {
    string result;
    for (int i = 0; i < 27; i++) {
        check(values[i] >= 0 && values[i] <= 4);
        result += char('0' + values[i]);
    }
    return result;
}
void run() {
    string rule, policy;
    int focus;
    check(bool(cin >> rule >> policy >> focus));
    check((rule == "sc" || rule == "cs" || rule == "cs-v2") && (policy == "B10" || policy == "B11" ||
                                            policy == "B12" || policy == "B13" ||
                                            policy == "B14" || policy == "base" ||
                                            (policy == "B15" && rule == "sc") ||
                                            (policy == "CS2" && rule == "cs-v2")));
    check(focus >= -1 && focus < 4);
    vector<int> wall(108);
    for (auto &t : wall)
        check(bool(cin >> t));
    regional::Table table(rule == "sc", wall, rule == "cs-v2" ? regional::Changsha::Gold : regional::Changsha::Legacy);
    string line;
    getline(cin, line);
    for (int i = 0; !table.done(); i++) {
        check(i < 350);
        auto common = table.view(0);
        cout << "STEP\t" << i << '\t' << common.phase << '\t' << common.actor << '\t' << common.left[0];
        for (int s = 0; s < 4; s++) {
            auto v = table.view(s);
            auto start = chrono::steady_clock::now();
            auto d = (policy == "base" || (focus != -1 && focus != s))
                         ? regional::choose(v, v.lack[s])
                         : policy == "CS2" ? regional::gold::play(v)
                         : policy == "B15" ? regional::b15Sichuan(v)
                         : policy == "B14" ? regional::b14(v)
                         : policy == "B13" ? regional::b13(v)
                         : policy == "B12" ? regional::b12(v)
                                           : attack(v, false, v.lack[s], policy == "B11");
            auto us =
                chrono::duration_cast<chrono::microseconds>(chrono::steady_clock::now() - start).count();
            cout << '\t' << counts(v.hand) << '\t' << counts(v.visible) << '\t' << v.tile << '\t'
                 << v.lack[s] << '\t' << v.retired[s] << '\t';
            for (auto &a : v.legal)
                cout << a << ';';
            cout << '\t' << d.action << '\t' << d.reason << '\t' << us << '\t';
            for (auto p : v.packs)
                cout << p.type << ',' << p.tile << ';';
        }
        cout << '\n' << flush;
        check(bool(getline(cin, line)));
        istringstream in(line);
        Replies responses;
        for (auto &a : responses)
            check(bool(getline(in, a, '\t')));
        check(in.eof());
        table.advance(responses);
    }
    auto scores = table.scores();
    check(accumulate(scores.begin(), scores.end(), 0) == 0);
    cout << "END";
    for (int score : scores)
        cout << '\t' << score;
    for (auto &x : table.transfers())
        cout << '\t' << x.from << ',' << x.to << ',' << x.amount << ',' << x.reason;
    cout << '\n';
}
} // namespace
void live_table();
int main(int argc, char **argv) {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    try {
        if (argc == 2 && string(argv[1]) == "--policies") {
            cout << "base B10 B11 B12 B13 B14 B15 CS2\n";
            return 0;
        }
        if (argc == 2 && string(argv[1]) == "--table")
            live_table();
        else
            run();
    } catch (const exception &e) {
        cerr << e.what() << '\n';
        return 1;
    }
}
