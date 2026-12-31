#include "attack.hpp"
#include "practice.hpp"
#include "regional.hpp"
#include <algorithm>
#include <random>
#include <sstream>
#include <stdexcept>

namespace mingju {
using namespace mcr;
vector<int> shuffleWall(int n, uint32_t seed) {
    vector<int> w;
    for (int i = 0; i < n; i++)
        w.push_back(i / 4);
    std::mt19937 rng(seed);
    // Fixed across libc++ and libstdc++.
    for (int i = n; i > 1; i--) {
        uint32_t x;
        do {
            x = rng();
        } while (x >= UINT32_MAX - UINT32_MAX % i);
        std::swap(w[i - 1], w[x % i]);
    }
    return w;
}
namespace {
thread_local string loaded;
thread_local vector<Network> nets;
Decision advise(const View &v, int policy, const string &path, Clock::time_point end) {
    if (policy == 10 || policy == 11) return attack(v, true, -1, policy == 11);
    if (policy == 5) {
        try {
            if (path.empty()) throw std::runtime_error("missing");
            if (loaded != path) {
                nets.clear();
                loaded.clear();
                nets.emplace_back(path);
                loaded = path;
            }
            return predict(v, nets, end);
        } catch (const std::exception &) {
            auto d = decide(v, 2, 0);
            d.reason = "B2 fallback " + d.reason;
            return d;
        }
    }
    if (policy == 3 || policy == 4 || policy == 7) return search(v, policy, 0, end);
    return decide(v, policy, 0);
}
void cards(std::ostream &out, const Counts &h) {
    for (int t = 0; t < 34; t++)
        for (int i = 0; i < h[t]; i++)
            out << code(t) << " ";
}
template <class T>
string play(T table, std::istream &input, int policy, const string &model, Clock::time_point end,
            ChangshaPlayer cs2 = nullptr) {
    constexpr bool standard = std::is_same_v<T, mcr::Table>;
    std::ostringstream events;
    for (int i = 0; !table.done(); i++) {
        if (i > 350) throw std::logic_error("loop");
        auto v = table.view(0);
        if constexpr (standard) {
            if (v.phase != "DRAW" && v.phase != "INIT" && v.phase != "DEAL")
                events << v.request.substr(2) << ";";
        }
        Replies r;
        if (v.legal.size() > 1 || v.legal[0] != "PASS") {
            if (!std::getline(input, r[0])) {
                std::ostringstream out;
                out << v.phase << "|";
                cards(out, v.hand);
                out << "|";
                for (auto &a : v.legal)
                    out << a << ";";
                Decision d;
                if constexpr (standard)
                    d = advise(v, policy, model, end);
                else if (policy == 902)
                    d = cs2(v);
                else if (policy == 10 || policy == 11)
                    d = attack(v, false, table.lack(0), policy == 11);
                else
                    d = regional::choose(v, table.lack(0), policy == 2);
                out << "|" << d.action << "|" << d.reason << "|";
                if constexpr (!standard)
                    for (auto &e : table.events())
                        out << e << ";";
                else
                    out << events.str();
                out << "|";
                for (auto p : v.packs)
                    out << (p.type == 1   ? "CHI "
                            : p.type == 2 ? "PENG "
                                          : "GANG ")
                        << code(p.tile) << ";";
                return out.str();
            }
        } else
            r[0] = "PASS";
        for (int s = 1; s < 4; s++) {
            auto obs = table.view(s);
            if constexpr (standard)
                r[s] = decide(obs, 1, 0).action;
            else
                r[s] = regional::choose(obs, table.lack(s)).action;
        }
        table.advance(r);
    }
    string extra;
    if (std::getline(input, extra)) throw std::invalid_argument("past end");
    std::ostringstream out;
    out << "END|||||";
    if constexpr (standard) {
        out << events.str() << "|";
        for (int n : table.result().scores)
            out << n << " ";
        out << "|" << table.phase() << " " << table.result().winner << " " << table.result().fan.total;
    } else {
        for (auto &e : table.events())
            out << e << ";";
        out << "|";
        for (int n : table.scores())
            out << n << " ";
        out << "|";
        for (auto &t : table.transfers())
            out << t.reason << " " << t.from << ">" << t.to << " +" << t.amount << ";";
    }
    return out.str();
}
} // namespace
string practice(const string &request, const string &model, int millis, ChangshaPlayer cs2) {
    auto until = Clock::now() + std::chrono::milliseconds(std::clamp(millis, 1, 3000));
    std::istringstream in(request);
    string rule, line, extra;
    uint32_t seed;
    int policy;
    std::getline(in, line);
    std::istringstream header(line);
    if (!(header >> rule >> seed >> policy) || header >> extra) throw std::invalid_argument("header");
    if (rule != "mcr-v1" || policy != 5 || model.empty()) {
        nets.clear();
        loaded.clear();
    }
    if (rule == "mcr-v1" && ((policy >= 1 && policy <= 5) || policy == 7 || policy == 10 || policy == 11))
        return play(mcr::Table(shuffleWall(136, seed), 0), in, policy, model, until);
    if (rule == "cs-v2" && policy == 902 && cs2)
        return play(regional::Table(false, shuffleWall(108, seed), regional::Changsha::Gold),
                    in, policy, model, until, cs2);
    if ((rule == "cs-v1" || rule == "cs-v2" || rule == "sc-v1") && (policy == 1 || policy == 2 || policy == 10 || policy == 11))
        return play(regional::Table(rule == "sc-v1", shuffleWall(108, seed), rule == "cs-v2" ? regional::Changsha::Gold : regional::Changsha::Legacy), in, policy, model, until);
    throw std::invalid_argument("profile");
}
} // namespace mingju
