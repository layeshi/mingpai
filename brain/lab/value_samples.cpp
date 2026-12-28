#include "archive_profile.hpp"
// Generate training labels only from executed public moves and settlement.
// Each seed contributes one deal, with the learner's seat rotating.
#include "b12.hpp"
#include "practice.hpp"
#include "regional.hpp"
#include "value.hpp"
#include <algorithm>
#include <fstream>
#include <stdexcept>

using namespace mingju;
using namespace mingju::regional;
namespace {
struct Record {
    HandInput x;
    size_t entry;
};
template <size_t N> void write(std::ofstream &file, const array<float, N> &r) {
    file.write(reinterpret_cast<const char *>(r.data()), sizeof(float) * N);
    if (!file)
        throw std::runtime_error("training output");
}
void sample(Changsha version, bool sc, const ValueModel *parent, int seed, std::ofstream &hand, std::ofstream &risk) {
    const int seat = seed % 4;
    regional::Table table(sc, shuffleWall(108, seed), version);
    std::vector<Record> states;
    // Vary the balance of big hands, speed, exposure and calls to cover
    // post-discard shapes both inside and outside the B12 distribution.
    int style = (seed / 4) % 8;
    Weights w = sc ? Weights{345, 74, 154, 14, 40, 109, 39, 226, 26, 28, 147, 11, 19}
                   : Weights{160, 75, 307, 10, 30, -27, 16, -2, 0, 0, 0, 0, 0};
    if (style == 1 || style == 4)
        w.flush = 430;
    if (style == 2)
        w.pungs = 410;
    if (style == 3 || style == 5) {
        w.flush = 140;
        w.pungs = 120;
        w.pairs = 120;
    }
    if (style == 6)
        w.pairs = 285;
    if (style % 2 == 1)
        w.risk = 125;
    if (style == 4 || style == 5)
        w.claim = 15;
    Style tuning{180, 100, 120, 0, 8, -10, -6, 0, 0, 13, 24, 3};
    if (style < 3)
        tuning = {155, 80, 170, 55, 16, -2, -4, 0, 0, 3, 8, 0};
    if (style == 3)
        tuning = {105, 90, 75, 15, 6, 2, -2, 0, 0, 0, 9, 2};
    if (style == 4)
        tuning = {230, 65, 190, 20, 8, -7, -5, 0, 0, 16, 34, 4};
    if (sc) {
        tuning = {330, 15, 235, 10, 7, 12, 0, 10, 42, 17, 13, 30};
        if (style < 3)
            tuning = {260, 10, 200, 0, 5, 12, 0, 15, 50, 23, 5, 42};
        if (style == 3)
            tuning = {250, 8, 160, 0, 10, 13, 0, 10, 62, 14, -6, 42};
        if (style == 4)
            tuning = {375, 10, 440, 10, 6, 12, 0, 8, 46, 21, 16, 38};
    }
    for (int step = 0; !table.done(); ++step) {
        if (step >= 350)
            throw std::runtime_error("unfinished");
        Replies a;
        auto v = table.view(seat);
        for (int s = 0; s < 4; ++s) {
            auto other = table.view(s);
            if (s != seat)
                a[s] = choose(other, other.lack[s]).action;
            else if (parent && style < 7)
                a[s] = valueAction(v, tuning, *parent).action;
            else
                a[s] = rankAction(v, w).action;
        }
        if (a[seat].find("PLAY ") == 0) {
            int t = parse(a[seat].substr(5));
            auto h = v.hand;
            --h[t];
            table.advance(a);
            bool hit = false;
            for (int s = 0; s < 4; ++s) {
                if (s == seat || v.retired[s] || v.lack[s] == t / 9)
                    continue;
                auto reply = table.view(s);
                auto op = choose(reply, reply.lack[s]).action;
                bool won = op == "HU";
                hit |= won;
                write(risk, riskInput(v, s, t));
                write(risk, array<float, 4>{float(won), float(won && reply.fan.total > 1),
                                            float(op.find("GANG ") == 0), float(op == "PENG")});
            }
            bool forced = false;
            for (int i = 0; i < 27; ++i)
                forced |= h[i] && i / 9 == v.lack[seat];
            if (!hit && !forced)
                states.push_back({handInput(v, h, v.packs), table.transfers().size()});
        } else
            table.advance(a);
    }
    for (auto &state : states) {
        array<float, 8> labels{};
        for (size_t i = state.entry; i < table.transfers().size(); ++i) {
            const auto &p = table.transfers()[i];
            if (p.to == seat && (p.reason == "HU" || p.reason == "SELF" || p.reason == "ROB")) {
                bool big = p.big;
                labels[0] = 1;
                labels[1] = big;
                labels[2] = sc && p.amount >= 4;
                labels[3] = sc && p.amount == 8;
                labels[4] = p.reason == "SELF";
                labels[5] = p.reason == "SELF" && big;
            }
            if (p.to == seat && p.reason == "GANG")
                labels[6] += p.amount / 6.f;
            if (p.reason == "CHECK")
                labels[7] += ((p.to == seat) - (p.from == seat)) * p.amount / 4.f;
        }
        write(hand, state.x);
        write(hand, labels);
    }
}
} // namespace

int main(int argc, char **argv) {
    const auto version = archiveProfile(argc, argv);
    if ((argc != 6 && argc != 7) || (string(argv[1]) != "cs" && string(argv[1]) != "sc"))
        return 2;
    ValueModel parent{};
    if (argc == 7) {
        std::ifstream input(argv[6], std::ios::binary);
        input.read(reinterpret_cast<char *>(parent.hand), sizeof(parent.hand));
        input.read(reinterpret_cast<char *>(parent.risk), sizeof(parent.risk));
        if (!input || input.peek() != EOF)
            return 2;
    }
    int first = std::stoi(argv[2]), count = std::stoi(argv[3]);
    std::ofstream hand(argv[4], std::ios::binary), risk(argv[5], std::ios::binary);
    for (int seed = first; seed < first + count; ++seed)
        sample(version, string(argv[1]) == "sc", argc == 7 ? &parent : nullptr, seed, hand, risk);
}
