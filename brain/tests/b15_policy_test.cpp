// Change only still hidden draws, including both Changsha birds, and
// exercise the actual action choice at identical points in both games.
#include "b15.hpp"
#include "practice.hpp"
#include "regional.hpp"
#include <algorithm>
#include <iostream>
#include <stdexcept>
using namespace mingju;
using namespace mingju::regional;
namespace {
void require(bool ok) {
    if (!ok)
        throw std::logic_error("B15 decision changed across equivalent snapshots");
}
int exercise(bool sc, int first) {
    vector<Balance> weights;
    if (sc) {
        for (int k :
             {4002, 4102, 4106, 4202, 4300, 4304, 4400, 4501, 4507, 4508, 4601, 4607, 4609, 4701, 4709,
              4712, 4901, 4906, 4907, 4908, 4912, 5101, 5106, 5201, 5206, 5301, 5303, 5401, 5403}) {
            Balance w{100, 100, 70, 350, 160, k, 5, 15, 55, 160, 460, 12, 0, 10, 15};
            w[22] = 65;
            if (k == 5106) {
                w[9] = 1;
                w[6] = 95;
                w[7] = -5;
            }
            if (k == 4908) {
                w[6] = 1;
                w[7] = 4;
                w[12] = 5;
                w[15] = 6;
                w[23] = 80;
            }
            if (k >= 4907)
                w[21] = 109;
            weights.push_back(w);
        }
    } else {
        for (int k : {411, 416, 701, 841, 431, 441, 451, 456, 461, 462, 471, 476, 511, 516,
                      541, 551, 556, 561, 571, 573, 581, 583, 591, 631, 633, 641, 651, 653,
                      661, 671, 673, 681, 682, 691, 695, 697, 698, 721, 723, 731, 732, 733,
                      741, 751, 761, 763, 771, 781, 782, 783, 784, 785, 786, 787, 791, 792, 793, 794, 795, 796, 797, 798, 799, 801, 802, 803, 804, 805, 806, 807, 808, 809, 810, 811, 812, 813}) {
            Balance w{6, 80};
            if (k == 681)
                w = {6, 7, 2, 5, 40, 1};
            if (k == 682)
                w = {6, 7, 2, 5, 75, 10, 45, 30, 0, 15};
            if (k == 695 || k == 697)
                w = {6, 1, 100, 200, 400, 30, 10, 100};
            if (k == 698)
                w = {6, 2, 80, 400, 0, 0, 100, 0, 0, 4, 120, 30, 30, 100, 10, 0, 40, 100, 5, 8};
            if (k == 721 || k == 723)
                w = {6, 1, 100, 200, 400, 30, 10, 100};
            if (k >= 731 && k <= 733) {
                w = {6, 3, 100, 600, 0, 0, 100};
                w[20] = 400;
                w[21] = 580;
                w[22] = 1;
            }
            if (k == 751)
                w = {6, 3, 100, 600, 0, 0, 100, 0, 0, 200, 400, 0, 100, 60, 0, 100, 80, 20, 100, 1, 2};
            if (k == 741)
                w = {6, 3, 100, 600, 0, 0, 100, 0, 0, 5, 4, 7, -2, 0, 4, 5, 6, -2, 0, 10, 15, 70, 1};
            if (k == 761 || k == 763)
                w = {6, 1, 100, 200, 400, 30, 10, 100};
            if (k == 771)
                w = {6, 1, 100, 200, 400, 30, 10, 100};
            if (k == 791 || k == 792 || k == 793)
                w = {6, 1, 100, 300, 400, 40, 0, 80, 30, 60};
            if (k == 813)
                w = {6, 3};
            if (k == 812)
                w = {6, 7};
            if (k == 811)
                w = {6, 2};
            if (k == 808)
                w = {6, 3, 1};
            if (k == 807)
                w = {6, 1};
            if (k == 806)
                w = {6, 1, 100, 280, 400, 40, 0, 100, 4, 10, 350, 450, 100};
            if (k == 803)
                w = {6, 3, 100, 300, 400, 40, 0, 100, 4, 10, 180, 400};
            if (k == 802)
                w = {6, 1, 100, 280, 400, 40, 0, 100, 4, 10, 100, 0, 0};
            if (k == 801)
                w = {6, 1, 100, 280, 400, 40, 0, 100, 4, 10, 100, 100, 100};
            if (k == 799)
                w = {6, 1, 100, 300, 400, 40, 0, 100, 5};
            if (k == 798)
                w = {6, 1, 100, 300, 400, 40, 0, 100, 20};
            if (k == 797)
                w = {6, 2, 100, 300, 430, 40, 0, 120};
            if ((k >= 794 && k <= 796) || k == 804 || k == 805 || k == 809 || k == 810)
                w = {6, 1, 100, 280, 400, 40, 0, 100, 4, 10};
            if (k == 691)
                w = {6, 2, 100, 300, 0, 0, 100};
            w[23] = k;
            weights.push_back(w);
        }
    }
    if (!sc) {
        for (int mode : {501, 605}) {
            Balance w{6};
            w[23] = 491;
            w[21] = mode;
            weights.push_back(w);
        }
        for (int mode : {501, 507, 509, 521, 529}) {
            Balance w{6, 100, 55, 180, 220, 15};
            w[17] = mode;
            if (mode == 529) {
                w[18] = 6;
                w[19] = 2;
                w[20] = 95;
                w[21] = 5;
                w[22] = 80;
            }
            w[23] = 431;
            weights.push_back(w);
        }
    }
    int checked = 0;
    for (int seed = first; seed < first + 12; seed++) {
        auto wall = shuffleWall(108, seed);
        regional::Table a(sc, wall);
        // Up to four kongs per player take replacements from the front,
        // after both reserved birds. Leave all 16 replacements untouched.
        if (sc)
            std::reverse(wall.begin() + 16, wall.begin() + 34);
        else {
            std::reverse(wall.begin() + 18, wall.begin() + 34);
            std::swap(wall[0], wall[18]);
            std::swap(wall[1], wall[19]);
        }
        regional::Table b(sc, wall);
        int seat = seed % 4;
        while (!a.done() && a.view(seat).left[0] > 34) {
            require(!b.done());
            auto v = a.view(seat), w = b.view(seat);
            require(v.legal == w.legal && v.hand == w.hand);
            if (v.legal.size() > 1 && v.phase != "START" && v.phase != "SWAP" && v.phase != "LACK") {
                auto x = balanceMoves(v, weights), y = balanceMoves(w, weights);
                require(x == y && x.size() == weights.size());
                for (size_t j = 0; j < x.size(); j++) {
                    require(balanceAction(v, weights[j]).action == x[j]);
                    require(std::find(v.legal.begin(), v.legal.end(), x[j]) != v.legal.end());
                    ++checked;
                }
            }
            Replies r;
            for (int s = 0; s < 4; s++) {
                auto p = a.view(s);
                r[s] = choose(p, p.lack[s]).action;
            }
            a.advance(r);
            b.advance(r);
        }
    }
    require(checked > 100);
    return checked;
}
} // namespace
int main() { std::cout << "cs " << exercise(false, 4400) << " sc " << exercise(true, 4500) << "\n"; }
