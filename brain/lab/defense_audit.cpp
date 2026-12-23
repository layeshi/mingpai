// Isolated diagnostic. Freeze public predictions before asking the judge about responses.
#include "attack.hpp"
#include "practice.hpp"
#include <algorithm>
#include <iostream>
#include <numeric>
#include <stdexcept>

using namespace mingju;
using namespace mingju::mcr;

struct Bucket {
    int total = 0, hit = 0;
    void add(bool y) {
        ++total;
        hit += y;
    }
    double rate() const { return (hit + 1.) / (total + 2.); }
};

struct Error {
    int count = 0;
    double predicted = 0, actual = 0, squared = 0;
    void add(double p, double y) {
        count++;
        predicted += p;
        actual += y;
        squared += (p - y) * (p - y);
    }
    void print(string name) const {
        if (!count) throw std::logic_error("empty bin");
        std::cout << name << ' ' << count << ' ' << predicted / count << ' '
                  << actual / count << ' ' << squared / count << '\n';
    }
};

int main() {
    // 96 development games, then 96 untouched diagnostic games with fixed B2 seats.
    Bucket turn[6][3]{}, risk[5]{};
    Error baseReady, adjustedReady, baseClaim, adjustedClaim, bands[5]{};
    for (int game = 0; game < 192; ++game) {
        bool fit = game < 96;
        Table table(shuffleWall(136, 880000 + game), game % 4);
        while (!table.done()) {
            Replies r;
            for (int s = 0; s < 4; ++s) r[s] = decide(table.view(s), 2, 0).action;
            if (table.phase() == "DRAW") {
                auto v = table.view(table.actor());
                for (int s = 0; s < 4; ++s) {
                    if (s == v.seat) continue;
                    auto &river = v.discarded[s], &packs = v.exposed[s];
                    int drops = std::accumulate(river.begin(), river.end(), 0);
                    int groups = std::accumulate(packs.begin(), packs.end(), 0) / 3;
                    auto &bin = turn[std::min(5, drops / 4)][std::min(2, groups)];
                    double ready = bin.rate();
                    Counts band{};
                    for (int t = 0; t < 34; ++t) if (v.hand[t]) {
                        int x = exposure(v, s, t, true);
                        band[t] = (x>0)+(x>=10)+(x>=25)+(x>=45);
                    }
                    // Label: at least one physically possible, legal 8-fan claim.
                    auto obs = table.view(s);
                    bool waiting = false;
                    for (int t = 0; t < 34; ++t) {
                        int used = obs.hand[t] + obs.visible[t];
                        for (auto p : obs.packs) if (!p.offer && p.tile == t) used += 4;
                        if (used >= 4) continue;
                        waiting |= evaluate(obs.hand, obs.packs, t, s, v.wind, false,
                                            v.visible[t]==3, false, v.left[(v.seat+1)%4]==0).total>=8;
                    }
                    if (fit) bin.add(waiting);
                    else {
                        baseReady.add(estimate(v,s,v.tile).ready,waiting);
                        adjustedReady.add(ready,waiting);
                    }
                    for (const auto &a : v.legal) if (a.find("PLAY ") == 0) {
                        int t = parse(a.substr(5));
                        auto branch = table;
                        auto actions = r;
                        actions[v.seat] = a;
                        branch.advance(actions);
                        auto reply = branch.view(s);
                        bool can = std::find(reply.legal.begin(),reply.legal.end(),"HU") != reply.legal.end();
                        auto &b = risk[band[t]];
                        if (fit) b.add(can);
                        else {
                            baseClaim.add(estimate(v,s,t).dealIn,can);
                            adjustedClaim.add(b.rate(),can);
                            bands[band[t]].add(b.rate(),can);
                        }
                    }
                }
            }
            table.advance(r);
        }
    }
    std::cout << "metric n predicted observed brier\n";
    baseReady.print("legacyReady");
    adjustedReady.print("binnedReady");
    baseClaim.print("legacyCanRon");
    adjustedClaim.print("binnedCanRon");
    for (int i=0; i<5; ++i) bands[i].print("exposure"+std::to_string(i));
}
