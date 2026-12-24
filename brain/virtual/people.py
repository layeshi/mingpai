"""Parametric clothed adults with two-bone elbow IK and fingertip targets."""

from motion import *
import gzip, re
from functools import lru_cache

assets = root / "build/virtual/assets"
mp = assets / "mpfb2-master/src/mpfb/data"
pack = assets / "system"
rig = json.loads((mp / "rigs/standard/rig.game_engine.json").read_text())
weights = json.loads((mp / "rigs/standard/weights.game_engine.json").read_text())[
    "weights"
]
A = np.array
norm = np.linalg.norm


def unit(v):
    return v / max(norm(v), 1e-8)


def turn(x, y):
    u = unit(x)
    v = unit(y)
    a, b, c = np.cross(u, v)
    M = A([[0, -c, b], [c, 0, -a], [-b, a, 0]])
    return np.eye(3) + M + M @ M / max(0.0001, 1 + u @ v)


def basis(forward, lateral):
    f = unit(forward)
    z = unit(np.cross(f, lateral))
    return np.column_stack((f, np.cross(z, f), z))


@lru_cache(None)
def obj(file):
    v = []
    uv = []
    ff = []
    tt = []
    groups = {}
    group = ""
    for row in file.read_text(errors="ignore").splitlines():
        if row.startswith("v "):
            v.append([float(q) for q in row.split()[1:4]])
        elif row.startswith("vt "):
            uv.append([float(q) for q in row.split()[1:3]])
        elif row.startswith("g "):
            group = row.split()[1]
        elif row.startswith("f "):
            vs = [p.split("/") for p in row.split()[1:]]
            face = [int(x[0]) - 1 for x in vs]
            groups.setdefault(group, set()).update(face)
            if "base.obj" != file.name or group == "body":
                ff.append(face)
                tt.append([int(x[1]) - 1 for x in vs])
    return A(v), A(uv), ff, tt, groups


def build(sex, age, scale):
    v, uv, ff, tt, groups = obj(mp / "3dobjs/base.obj")
    v = v.copy()
    for name, factor in [("young", 1 - age), ("old", age)]:
        for target in [
            f"asian-{sex}-{name}",
            f"universal-{sex}-{name}-averagemuscle-averageweight",
        ]:
            with gzip.open(mp / f"targets/macrodetails/{target}.target.gz") as f:
                if not f.peek(1):
                    continue
                vals = np.loadtxt(f)
            v[vals[:, 0].astype(int)] += factor * vals[:, 1:]
    return v * scale


def xyz(v):
    return v[:, [0, 2, 1]] * A([10, -10, 10])


def bind(v):
    _, _, ff, tt, groups = obj(mp / "3dobjs/base.obj")

    def pt(g):
        return v[list(groups[g])].mean(axis=0)

    joints = {k: pt(b["head"]["cube_name"]) for k, b in rig.items()}
    ends = {k: pt(b["tail"]["cube_name"]) for k, b in rig.items() if k != "Root"}
    w = np.zeros((len(v), len(rig)))
    for n, k in enumerate(rig):
        for j, x in weights[k]:
            w[j, n] = x
    w /= np.maximum(w.sum(axis=1)[:, None], 1e-12)
    return joints, ends, w, pt


def conform(file, v, w):
    data = file.read_text(errors="ignore")
    ob = file.parent / re.search(r"(?m)^obj_file\s+(.*)", data)[1].strip()
    _, uv, ff, tt, _ = obj(ob)
    off = A([1.0, 1.0, 1.0])
    for axis, i, j, d in re.findall(r"([xyz])_scale\s+(\d+)\s+(\d+)\s+([\d.]+)", data):
        k = "xyz".index(axis)
        off[k] = abs(v[int(i), k] - v[int(j), k]) / float(d)
    raw = re.split(r"(?m)^verts\b.*\n", data)[1].split("delete_verts")
    rows = []
    for row in raw[0].splitlines():
        if not row.strip() or not row.strip()[0].isdigit():
            continue
        vals = list(map(float, row.split()))
        if len(vals) == 1:
            vals = vals * 3 + [1, 0, 0, 0, 0, 0]
        rows.append(vals)
    a = A(rows)
    ids = a[:, :3].astype(int)
    rel = a[:, 3:6, None]
    vertices = (v[ids] * rel).sum(axis=1) + a[:, 6:9] * off
    ww = (w[ids] * np.abs(rel)).sum(axis=1)
    ww /= np.maximum(ww.sum(axis=1)[:, None], 1e-9)
    deleted = set()
    if len(raw) > 1:
        for start, end in re.findall(r"(\d+)(?:\s*-\s*(\d+))?", raw[1]):
            deleted.update(range(int(start), int(end or start) + 1))
    return xyz(vertices), uv, ff, tt, ww, deleted


# Rest coordinates are those of the MPFB game_engine rig, in centimetres.
def solve(a, b, L, M, pole):
    d = unit(b - a)
    l = min(L + M - 0.001, max(abs(L - M) + 0.001, norm(b - a)))
    u = (l * l + L * L - M * M) / (2 * l)
    return a + d * u + unit(pole - d * (pole @ d)) * math.sqrt(max(0, L * L - u * u))


def pose(s, t, j, e):
    # Maps the character's local (-Y) direction towards table centre.
    R = rot(pi + s * pi / 2)
    O = R @ A([0, 80.0 if s == 0 else 71.0, -21.7])
    m = {}

    def bone(k, T, at):
        m[k] = (T, at - T @ j[k])

    def world(k, pt):
        T, v = m[k]
        return T @ pt + v

    bend = 0.137 + 0.015 * sin(2 * t + s)
    if s == 0:
        bend += 0.11 * ease(5.5, 6.7, t) * (1 - ease(7.2, 8.2, t))
    if performance:
        active = [
            (i, a, b)
            for seat, h, i, a, b in takes
            if seat == s and a - 0.55 < t < b + 0.55
        ]
        bend = 0.13 + 0.024 * sin(t * 1.7 + performance.cfg["cast"][s])
        for i, a, b in active:
            reach = state(i, t)[2][:3]
            distance = norm(reach[:2] - O[:2])
            bend += (
                min(0.095 if s == 0 else 0.22, max(0, (distance - 35) * 0.007))
                * ease(a - 0.55, a, t)
                * (1 - ease(b, b + 0.55, t))
            )
    trunk = R @ rx(bend)
    for k in [
        "Root",
        "pelvis",
        "spine_01",
        "spine_02",
        "spine_03",
        "clavicle_l",
        "clavicle_r",
    ]:
        bone(k, trunk, O + trunk @ j[k])
    look = 0.19 * sin(t * 1.2 + s) + 0.19 * sin(0.54 * t + s)
    nod = 0.43 + 0.09 * cos(0.75 * t + s)
    if s == 2:
        nod -= 0.19 * ease(1.9, 2.4, t) * (1 - ease(2.6, 3.3, t))
    if s == 3:
        look -= 0.23 * ease(3.3, 4.3, t) * (1 - ease(5.5, 6.2, t))
    if performance:
        phase = performance.cfg["cast"][s]
        look = 0.18 * sin(0.86 * t + phase) + 0.12 * sin(1.4 * t + s)
        nod = 0.4 + 0.18 * cos(0.8 * t + phase)
        if active:
            i, a, b = active[0]
            aim = R.T @ (state(i, t)[2][:3] - O)
            u = ease(a - 0.55, a, t) * (1 - ease(b, b + 0.55, t))
            look += u * (math.atan2(aim[0], -aim[1]) * 0.58 - look)
            nod += u * (0.63 - nod)
    if s == 0:
        _, cam = pov(t)
        d = R.T @ -cam[:, 2]
        look = math.atan2(d[0], -d[1])
        nod = -math.asin(d[2])
    bone(
        "neck_01",
        R @ rot(look * 0.46) @ rx(nod * 0.65),
        world("spine_03", j["neck_01"]),
    )
    bone("head", R @ rot(look) @ rx(nod), world("neck_01", j["head"]))
    for side, letter in [(-1, "r"), (1, "l")]:
        suf = "_" + letter

        def setdir(k, origin, d, pre):
            bone(k, turn(pre @ (e[k] - j[k]), d) @ pre, origin)

        th = "thigh" + suf
        calf = "calf" + suf
        hip = world("pelvis", j[th])
        setdir(th, hip, R @ A([side * 0.14, -1, -0.18]), R)
        setdir(calf, world(th, e[th]), R @ A([0, 0.18, -1]), R)
        for n in ["foot", "ball"]:
            bone(n + suf, R, world(calf, j[n + suf]))
        arm = "upperarm" + suf
        fore = "lowerarm" + suf
        hand = "hand" + suf
        shoulder = world("clavicle" + suf, j[arm])
        idle = A(
            [
                side * ([25, 14, 16, 12][s] + side * 0.7 + 0.55 * sin(s + t * 0.81)),
                42.6 + 0.35 * cos(s + t + side),
                1.9 + 0.14 * sin(2 * t + s),
            ]
        )
        if (s, side) in [(1, 1), (2, -1), (3, 1)]:
            idle[0] *= 0.62
            idle[1] += 1.4
            idle[2] += 0.3 + 0.9 * (0.5 + 0.5 * cos(t * 2.4 + s))
        goal = R @ idle
        g = 0
        wide = False
        u = 0
        angle = -side * (0.87 + 0.21 * sin(s + side * 1.4))
        depth = 1.55
        take = grip(s, side, t)
        if take:
            p, u, g, wide = take
            goal = (1 - u) * goal + u * p[:3]
            depth = 1.1 + abs(sin(p[3])) * 0.96
            angle = angle * (1 - u) + u * (-side * 0.23)
        orient = R @ rot(angle)
        # Root at wrist. Knuckles stay above the tile while the fingertips close.
        v = j["middle_01" + suf] - j[hand]
        x = j["index_01" + suf] - j["pinky_01" + suf]
        rest = basis(v, x)
        dst = basis(A([0, -1, -0.25]), A([-side, 0, 0.08]))
        handT = orient @ dst @ rest.T
        wrist = goal + orient @ A([side * 0.85, 9.5 + 1.25 * u, 7.75 - 4.55 * (1 - u)])
        upper = norm(e[arm] - j[arm])
        lower = norm(e[fore] - j[fore])
        elbow = solve(
            shoulder,
            wrist,
            upper,
            lower,
            R @ A([side * (0.67 if s == 0 else 0.41), -0.08, -1]),
        )
        setdir(arm, shoulder, elbow - shoulder, R)
        ref = turn(R @ (e[fore] - j[fore]), wrist - elbow) @ R
        # Blend forearm roll toward the palm to avoid a discontinuity at the cuff.
        from mathutils import Matrix

        ref2 = turn(handT @ (e[fore] - j[fore]), wrist - elbow) @ handT
        bone(
            fore,
            A(
                Matrix(ref)
                .to_quaternion()
                .slerp(Matrix(ref2).to_quaternion(), 0.51)
                .to_matrix()
            ),
            elbow,
        )
        bone(hand, handT, wrist)
        for q, digit in enumerate(["index", "middle", "ring", "pinky", "thumb"]):
            aa, bb, cc = [digit + "_0" + str(i) + suf for i in (1, 2, 3)]
            a = world(hand, j[aa])
            lengths = [norm(e[k] - j[k]) for k in (aa, bb, cc)]
            if q == 4:
                offset = A([-side * 1.1, depth + 0.70 + 1.9 * (1 - g), 0.38])
                pole = A([-side * 1.7, 0.8, 0.1])
            else:
                offset = A(
                    [
                        side * ([-1.37, 0.34, 2.1, 3.6][q]),
                        -depth - 0.69 - 0.9 * (1 - g) + 0.37 * q,
                        [0.5, 0.38, 1.25, 2.25][q] + 0.45 * (1 - g),
                    ]
                )
                if wide and q == 2:
                    offset[2] = 0.72
                pole = A([side * (q - 1) * 0.11, -1, 1.23])
            target = goal + orient @ offset
            # Relaxed hands curl forwards, never back over the knuckles.
            if q == 4:
                idleTarget = a + orient @ A([-side * 2.7, -5.3, -2.8])
            else:
                idleTarget = a + orient @ A(
                    [
                        side * (q - 1) * 0.30,
                        -sum(lengths)
                        * (0.76 + 0.06 * sin(t * 1.2 + s + side) + 0.05 * cos(q)),
                        0.78 - a[2] + 0.17 * q,
                    ]
                )
            target = u * target + (1 - u) * idleTarget
            L, M, N = lengths
            b = solve(a, target, L, M + N - 0.48, orient @ pole)
            c = solve(b, target, M, N, orient @ pole)
            for k, o, y in [(aa, a, b), (bb, b, c), (cc, c, target)]:
                base = handT
                setdir(k, o, y - o, base)
    return A([np.column_stack(m[k]) for k in rig])


profiles = [
    (
        "male",
        0.20,
        1.06,
        "male_casualsuit06",
        "short04",
        "young_asian_male",
        "eyebrow001",
    ),
    (
        "female",
        0.20,
        1.03,
        "female_sportsuit01",
        "bob01",
        "young_asian_female",
        "eyebrow005",
    ),
    (
        "male",
        0.39,
        1.08,
        "male_casualsuit01",
        "short02",
        "middleage_asian_male",
        "eyebrow002",
    ),
    (
        "female",
        0.32,
        1.05,
        "female_casualsuit01",
        "ponytail01",
        "middleage_asian_female",
        "eyebrow008",
    ),
    (
        "male",
        0.56,
        1.08,
        "male_casualsuit05",
        "short01",
        "old_asian_male",
        "eyebrow003",
    ),
    (
        "female",
        0.11,
        1.03,
        "female_sportsuit01",
        "bob02",
        "young_asian_female",
        "eyebrow006",
    ),
]


def body(profile):
    sex, age, scale, suit, hair, skin, brow = profiles[profile]
    v = build(sex, age, scale)
    p = xyz(v)
    j, e, w, pt = bind(p)
    parts = []
    hidden = set()
    for folder, name in [
        ("clothes", suit),
        ("hair", hair),
        ("eyebrows", brow),
        ("eyes", "high-poly"),
    ]:
        path = pack / folder / name
        verts, uv, faces, tex, wt, d = conform(path / (name + ".mhclo"), v, w)
        if folder == "clothes":
            hidden = d
        texture = (
            pack / "eyes/materials/brown_eye.png"
            if folder == "eyes"
            else next(path.glob("*diffuse.png" if folder != "eyebrows" else "*.png"))
        )
        parts.append((folder, verts, uv, faces, tex, wt, texture))
    _, uv, faces, tex, _ = obj(mp / "3dobjs/base.obj")
    ff, tt = zip(
        *[(f, t) for f, t in zip(faces, tex) if not all(i in hidden for i in f)]
    )
    parts.append(
        ("skin", p, uv, ff, tt, w, next((pack / "skins" / skin).glob("*.png")))
    )
    return j, e, parts, [pt("joint-" + k + "-eye") for k in ["r", "l"]]
