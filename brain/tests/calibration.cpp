// Offline labels are computed after the policy is called. Never pass another
// seat's observation or the outcome of a hypothetical action to the predictor.
#include "practice.hpp"
#include <algorithm>
#include <iostream>
#include <stdexcept>
using namespace mingju::mcr;
struct Metric {
    double expected = 0, actual = 0;
    int n = 0;
    void add(double p, double y) {
        expected += p;
        actual += y;
        n++;
    }
    void print(const char *name) const {
        if (n) std::cout << name << " " << n << " " << expected / n << " " << actual / n << "\n";
    }
};
int main() {
    Metric ready, threat, deal, loss, adapt;
    std::atomic<bool> cancelled{true};
    Behavior session;
    for (int seed = 0; seed < 24; seed++) {
        Table table(mingju::shuffleWall(136, seed + 5800), seed % 4);
        while (!table.done()) {
            Replies r;
            for (int i = 0; i < 4; i++)
                r[i] = decide(table.view(i), 2, 0).action;
            if (table.phase() == "DRAW") {
                auto v = table.view(table.actor());
                if (search(v, 7, 0, Clock::time_point::max(), &cancelled).action != r[v.seat])
                    throw std::runtime_error("cancel lost completed result");
                for (int s = 0; s < 4; s++)
                    if (s != v.seat) {
                        auto obs = table.view(s);
                        bool waiting = false, high = false;
                        for (int t = 0; t < 34; t++) {
                            if (obs.hand[t] + obs.visible[t] >= 4) continue;
                            auto f = evaluate(obs.hand, obs.packs, t, s, v.wind, false,
                                              v.visible[t] == 3, false, v.left[(v.seat + 1) % 4] == 0);
                            waiting |= f.total >= 8;
                            high |= f.total >= 16;
                        }
                        for (auto &a : v.legal)
                            if (a.find("PLAY ") == 0) {
                                int t = parse(a.substr(5));
                                auto p = estimate(v, s, t);
                                ready.add(p.ready, waiting);
                                threat.add(p.threat, high);
                                adapt.add(estimate(v, s, t, session.prior(s)).ready, waiting);
                                auto branch = table;
                                auto choices = r;
                                choices[v.seat] = a;
                                branch.advance(choices);
                                auto reply = branch.view(s);
                                bool hu = std::find(reply.legal.begin(), reply.legal.end(), "HU") !=
                                          reply.legal.end();
                                deal.add(p.dealIn, hu);
                                if (hu) loss.add(p.loss, 8 + reply.fan.total);
                            }
                    }
            }
            table.advance(r);
        }
        for (int s = 0; s < 4; s++)
            session.record(s, table.result().winner == s);
    }
    session.clear();
    if (session.prior(0) != 0) throw std::logic_error("history leaked");
    ready.print("ready");
    threat.print("threat16");
    deal.print("canRon");
    loss.print("lossIfRon");
    adapt.print("adaptiveReady");
}
