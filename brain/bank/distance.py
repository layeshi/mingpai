"""Independent dynamic program shared by the corpus author and closed-hand tests."""

from collections import Counter
from functools import lru_cache

TILES = [s + str(n) for s in "wpb" for n in range(1, 10)] + list("ESWNRGH")


# Independent oracle: walk ranks left to right and charge missing tiles
# to a full target (4 melds, 1 pair). Carry runs starting at previous ranks.
@lru_cache(None)
def cost(ranks):
    states = {(0, 0, 0, 0): 0}
    for i, count in enumerate(ranks):
        nxt = {}
        for (melds, eye, due, later), missing in states.items():
            for triplet in range(min(1, 4 - melds) + 1):
                for pair in range(2 - eye):
                    max_runs = 4 - melds - triplet if len(ranks) == 9 and i < 7 else 0
                    for runs in range(max_runs + 1):
                        needed = due + 3 * triplet + 2 * pair + runs
                        if needed > 4:
                            continue
                        key = (melds + triplet + runs, eye + pair, later + runs, runs)
                        nxt[key] = min(nxt.get(key, 99), missing + max(0, needed - count))
        states = nxt
    return {(m, e): v for (m, e, _, _), v in states.items()}


def distance(cards):
    count = Counter(cards)
    totals = {(0, 0): 0}
    for i in (0, 9, 18, 27):
        nxt = {}
        table = cost(tuple(count[t] for t in TILES[i : i + 9]))
        for (g, p), v in table.items():
            for (m, e), w in totals.items():
                if g + m <= 4 and p + e <= 1:
                    key = (g + m, p + e)
                    nxt[key] = min(nxt.get(key, 99), v + w)
        totals = nxt
    return totals[4, 1] - 1
