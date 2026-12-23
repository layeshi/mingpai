// Separate oracle for synthetic exercises. Never call the strategy under test.
#include "regional.hpp"
#include "shape.hpp"
#include "shanten.h"
#include <iostream>
#include <stdexcept>

using namespace mingju;
using namespace std;
using mahjong::tile_t;
tile_t tile(int t) { return mahjong::make_tile("1324"[t / 9] - '0', t % 9 + 1); }

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    string category;
    int offer, left, lack;
    Shape shape;
    while (cin >> category >> offer >> left >> lack) {
        Counts h{}, pool{};
        for (auto &n : h) cin >> n;
        for (auto &n : pool) cin >> n;
        if (!cin) throw runtime_error("truncated question");
        if (category == "rules") {
            cout << "win=" << (shape.shanten(h) == -1);
        } else if (category == "efficiency") {
            int d = shape.shanten(h);
            cout << "shanten=" << d;
            for (int t = 0; t < 34; t++) if (pool[t]) {
                ++h[t];
                if (shape.shanten(h) < d) cout << ' ' << label(t) << '=' << pool[t];
                --h[t];
            }
        } else {
            auto score = [&](string move, Counts after) {
                int value = 0;
                if (category == "high_value") {
                    for (int i = 0; i < 27; ++i) if (pool[i]) {
                        ++after[i];
                        value += pool[i] * regional::points(after, {}, lack);
                        --after[i];
                    }
                } else {
                    tile_t rest[13]{};
                    int n = 0;
                    for (int t = 0; t < 34; t++)
                        for (int i = 0; i < after[t]; ++i) {
                            if (n == 13) throw runtime_error("too many tiles");
                            rest[n++] = tile(t);
                        }
                    mahjong::useful_table_t useful{};
                    if (mahjong::is_regular_wait(rest, n, &useful))
                        for (int i = 0; i < 34; i++) if (useful[tile(i)]) value += pool[i];
                }
                cout << move << '=' << value << ' ';
            };
            auto play = [&](string prefix, Counts cards) {
                for (int i = 0; i < 34; ++i) if (cards[i]) {
                    --cards[i];
                    score(prefix + label(i), cards);
                    ++cards[i];
                }
            };
            if (category != "claims") play("", h);
            else {
                score("过", h);
                if (offer < 0 || offer >= 34) throw runtime_error("invalid offer");
                if (h[offer] >= 2) {
                    Counts rest = h;
                    rest[offer] -= 2;
                    play("碰_打", rest);
                    if (rest[offer] == 1) {
                        --rest[offer];
                        score("杠", rest);
                    }
                }
                if (left && offer < 27)
                    for (int m = max(1,offer-1); m <= min(25,offer+1); ++m) {
                        if (m%9==0 || m%9==8) continue;
                        Counts rest = h;
                        ++rest[offer];
                        if (--rest[m-1]>=0 && --rest[m]>=0 && --rest[m+1]>=0)
                            play("吃"+label(m)+"_打",rest);
                    }
            }
        }
        cout << '\n';
    }
}
