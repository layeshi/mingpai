"""Black-box tests of the P1 basic closed-hand contract. No network or external model."""
import ast
import random
import subprocess
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BIN = Path(sys.argv[1]).resolve()
CONCEPT = (ROOT / 'fixtures/concept.view').read_text()
SICHUAN = (ROOT / 'fixtures/sichuan.view').read_text()
TILES = [s + str(n) for s in 'wpb' for n in range(1, 10)] + list('ESWNRGH')
CALLS = 0
PARITY = []


def run(view, prefix=None):
    global CALLS
    CALLS += 1
    p = subprocess.run([BIN], input=view, text=True, capture_output=True, timeout=5)
    out = p.stdout.strip()
    assert out and p.returncode == int(out.startswith('error ')), (view, out, p.stderr)
    if prefix is not None:
        assert out.startswith(prefix), (view, prefix, out)
    PARITY.append((view, out))
    return out


def view(tiles):
    phase = 'draw' if len(tiles) == 13 else 'discard'
    return 'basic-v1 1 1 1 0 ' + phase + ' -\nhand ' + ' '.join(tiles) + '\n'


def cases():
    # The original file is concept-film data, never executed by this suite.
    tree = ast.parse((ROOT.parent / 'src/tabledata.py').read_text())
    source = {a.targets[0].id: ast.literal_eval(a.value) for a in tree.body
              if isinstance(a, ast.Assign) and a.targets[0].id in ('hand', 'out')}
    lines = CONCEPT.splitlines()
    assert lines[1].split()[1:] == source['hand']
    for seat, row in enumerate(source['out']):
        assert [l.split()[3] for l in lines[2:] if int(l.split()[1]) == seat] == row
    original = run(CONCEPT, 'best E shanten=0 unseen=8 b3=4 b6=4')
    assert len(original.splitlines()) == 13
    assert 'w1=3' in next(l for l in original.splitlines() if l.startswith('also w1 '))
    assert run(CONCEPT + lines[-1] + '\n') == original
    run(CONCEPT + '20 3 out w1', 'error conflicting-id')
    run(CONCEPT + '21 1 out E', 'error fifth-copy')
    run(CONCEPT + '21 0 wall b3', 'error action')
    run(CONCEPT.replace('basic-v1', 'basic-v2'), 'error rule')
    mcr = CONCEPT.replace('basic-v1', 'mcr-v1')
    run(mcr, 'confirm wind')
    mcr = mcr.replace('discard -', 'discard - 0')
    win = run(mcr, 'mcr-v1 minimum=8')
    assert 'E b3 unseen=4 ron=5 self=7 legal=NN' in win
    assert 'E b6 unseen=4 ron=13 self=15 legal=YY' in win
    assert 'E b6' not in run(mcr+''.join(f'{i+21} 1 out b6\n' for i in range(4)))
    assert run(CONCEPT + (lines[-1]+'\n')*10) == original
    assert run(CONCEPT + '21 1 out b3\n22 1 out b3\n').startswith('best E shanten=0 unseen=6 b3=2')
    assert run(CONCEPT) == original
    run(CONCEPT.replace('w1', '?', 1), 'confirm hand')
    run(CONCEPT.replace('w1', 'w0', 1), 'error tile')
    run(CONCEPT + '21 1 out ?', 'confirm public')
    run(CONCEPT.replace('1 0 out N', '30 0 out N'), 'error order')
    run(SICHUAN, 'win sc-v1')
    cs = SICHUAN.replace('sc-v1','cs-v1').replace('discard b','discard -')
    run(cs, 'cs-v1')
    run(cs.replace('p6','p5'), 'win cs-v1')
    assert all(x.startswith('p') for x in run(SICHUAN.replace('discard b','discard p')).splitlines()[1:])
    run(SICHUAN.replace('discard b', 'discard ?'), 'confirm missing-suit')
    run(SICHUAN.replace('w1', 'E'), 'error tile')
    run(SICHUAN + '1 0 out w3\n2 1 chi 1 w1 w2', 'error claim')
    closed = source['hand'][:-1]
    waiting = view(closed)
    run(waiting, 'draw shanten=0 unseen=8 b3=4 b6=4')
    run(view(closed + ['b3']), 'win')
    # Regression: an honors cache entry once collided with a numbered suit.
    mixed = 'b3 N b2 w8 w3 p9 p4 S b5 p2 b9 b1 b3'.split()
    run(view(mixed), 'draw shanten=4 unseen=70 ')
    run(waiting + '1 0 out b3\n2 1 pon 1 b3 b3', 'draw shanten=0 unseen=5 b3=1')
    run(waiting + '1 0 out b3\n2 1 kong 1 b3 b3 b3', 'draw shanten=0 unseen=4 b3=0')
    run(waiting + '1 0 out b3\n2 1 chi 1 b4 b5\n3 2 pon 1 b3 b3', 'error claim')
    run(waiting + '1 0 out b3\n2 1 chi 1 b4 b6', 'error claim')
    assert run(waiting) == run(view(closed[::-1]))
    exhausted = ''.join(f'{i+1} 1 out b3\n' for i in range(4))
    run(waiting + exhausted, 'draw shanten=0 unseen=4 b3=0 b6=4')
    far = 'w1 w9 p1 p9 b1 b9 E S W N R G H'.split()
    run(view(far), 'draw shanten=8 ')
    # Seven pairs and thirteen orphans are outside this basic rule.
    assert run(view(far + ['H'])).count('best ') > 1
    assert run(view('E E S S W W N N R R G G H H'.split())).startswith('best ')
    assert run(CONCEPT) == original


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
        table = cost(tuple(count[t] for t in TILES[i:i+9]))
        for (g, p), v in table.items():
            for (m, e), w in totals.items():
                if g + m <= 4 and p + e <= 1:
                    key = (g + m, p + e)
                    nxt[key] = min(nxt.get(key, 99), v + w)
        totals = nxt
    return totals[4, 1] - 1


def oracle():
    rng = random.Random(20261222)
    deck = TILES * 4
    samples = [rng.sample(deck, 13) for _ in range(60)]
    samples += [rng.sample(TILES[:9] * 4, 13) for _ in range(12)]
    samples += [rng.sample(TILES[-7:] * 4, 13) for _ in range(8)]
    for cards in samples:
        result = run(view(cards), 'draw ')
        stats = {k: int(v) for k, v in (item.split('=') for item in result.split()[1:])}
        d = distance(cards)
        effective = {t: 4 - cards.count(t) for t in TILES
                     if cards.count(t) < 4 and distance(cards + [t]) < d}
        expected = dict(effective, shanten=d, unseen=sum(effective.values()))
        assert stats == expected, (cards, stats, expected)

    for cards in samples[:6] + samples[60:63] + samples[-3:]:
        full = cards + [rng.choice(list((Counter(deck) - Counter(cards)).elements()))]
        lines = run(view(full)).splitlines()
        if distance(full) == -1:
            assert lines == ['win']
            continue
        expected = []
        for tile in sorted(set(full), key=TILES.index):
            after = full.copy()
            after.remove(tile)
            d = distance(after)
            live = {t: 4 - full.count(t) for t in TILES
                    if after.count(t) < 4 and distance(after + [t]) < d}
            expected.append((d, -sum(live.values()), tile, live))
        expected.sort(key=lambda row: row[:2])
        assert len(lines) == len(expected)
        for line, (d, neg, tile, live) in zip(lines, expected):
            fields = line.split()
            tag = 'best' if (d, neg) == expected[0][:2] else 'also'
            assert fields[:2] == [tag, tile], (full, line, tile, tag)
            values = {k: int(v) for k, v in (s.split('=') for s in fields[2:])}
            assert values == dict(live, shanten=d, unseen=-neg), (full, line, live)


if __name__ == '__main__':
    cases()
    oracle()
    if len(sys.argv)>2:
        import base64
        encode = lambda s: base64.b64encode(s.encode()).decode()
        Path(sys.argv[2]).write_text(''.join(encode(v)+'\t'+encode(o)+'\n' for v,o in PARITY))
    print(f'{CALLS} calls, including 80 draw and 12 discard oracle comparisons, passed')
