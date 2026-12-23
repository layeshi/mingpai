#include "network.hpp"
#include "attack.hpp"
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
using namespace mingju::mcr;
using namespace std;
namespace {
void require(bool ok) {
    if (!ok) throw invalid_argument("invalid match input");
}
void seats(ostream &out, Seats values) {
    for (auto x : values)
        out << '\t' << x;
}
void play(istream &in, ostream &out) {
    string mode;
    int wind;
    require(bool(in >> mode >> wind) && (mode == "replay" || mode == "play"));
    bool replay = mode == "replay";
    Seats policy{};
    array<mt19937, 4> rng;
    if (!replay)
        for (int s = 0; s < 4; s++) {
            uint32_t seed;
            require(bool(in >> policy[s] >> seed));
            rng[s].seed(seed);
        }
    int branch = -1, seat = -1;
    string overrideAction;
    if (!replay) {
        require(bool(in >> branch >> seat >> overrideAction));
        require(branch == -1 || (branch >= 0 && seat >= 0 && seat < 4));
        for (char &ch : overrideAction)
            if (ch == '_') ch = ' ';
    }
    vector<int> wall;
    for (int i = 0; i < 136; i++) {
        string tile;
        require(bool(in >> tile));
        wall.push_back(parse(tile));
    }
    Table table(wall, wind);
    vector<Network> single, ensemble, quant;
    for (int p : policy)
        if (p == 5 || p == 8 || p == 9) {
            auto &nets = p == 8 ? ensemble : p == 9 ? quant : single;
            if (!nets.empty()) continue;
            const char *path = getenv("MINGJU_MODELS");
            if (!path) continue;
            try {
                for (int i = p == 8 ? 0 : 2; i < 3; i++)
                    nets.emplace_back(string(path) + "/s" + to_string(i) +
                                      (p == 9 ? "-8.bin" : "-16.bin"));
            } catch (const exception &) {
                nets.clear();
            }
        }
    int steps = 0;
    for (; !table.done(); steps++) {
        require(steps < 300);
        Replies replies;
        out << table.phase() << '\t' << table.actor() << '\t' << table.tile();
        seats(out, table.remaining());
        for (int s = 0; s < 4; s++) {
            auto v = table.view(s);
            out << '\t' << v.request << '\t' << v.fan.total;
            if (replay) {
                string a;
                require(bool(in >> a));
                for (char &ch : a)
                    if (ch == '_') ch = ' ';
                replies[s] = a;
            } else {
                auto start = chrono::steady_clock::now();
                Decision d;
                int p = policy[s];
                auto random = rng[s]();
                if (p == 5 || p == 8 || p == 9) {
                    if (v.legal.size() == 1)
                        d = {v.legal.front(), "only"};
                    else
                        try {
                            d = predict(v, p == 8 ? ensemble : p == 9 ? quant : single);
                        } catch (const exception &e) {
                            d = decide(v, 2, random);
                            d.reason = "fallback " + string(e.what());
                        }
                } else if (p == 10 || p == 11)
                    d = mingju::attack(v, true, -1, p == 11);
                else
                    d = decide(v, p, random);
                auto us =
                    chrono::duration_cast<chrono::microseconds>(chrono::steady_clock::now() - start)
                        .count();
                if (steps == branch && s == seat) d = {overrideAction, "branch"};
                replies[s] = d.action;
                out << '\t';
                for (int t = 0; t < 34; t++)
                    for (int i = 0; i < v.hand[t]; i++)
                        out << code(t);
                out << '\t';
                for (auto &a : v.legal)
                    out << a << ';';
                out << '\t' << d.action << '\t' << d.reason << '\t' << us << '\t';
                for (auto p : v.packs)
                    out << p.type << code(p.tile) << p.offer << ';';
            }
        }
        out << '\n';
        table.advance(replies);
    }
    require(branch < steps);
    string extra;
    require(!(in >> extra));
    auto &r = table.result();
    out << table.phase() << '\t' << r.winner << '\t' << r.payer << '\t' << r.robbed << '\t'
        << r.fan.total;
    seats(out, r.scores);
    seats(out, table.remaining());
    out << '\t' << r.fan.details << '\n';
}
} // namespace
int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    string line;
    while (getline(cin, line)) {
        istringstream in(line);
        try {
            play(in, cout);
        } catch (const exception &e) {
            cout << "ERROR\t" << e.what() << '\n';
        }
        cout << '\n' << flush;
    }
}
