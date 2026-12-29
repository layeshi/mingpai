"""Blender driver. Execute from project root, see README.md."""

import sys, os

sys.path[:0] = [os.getcwd() + "/src", os.getcwd() + "/brain/virtual"]
from base import *
from people import *
from mathutils import Matrix
import shutil

variant = performance.cfg if performance else {}
home = variant.get("room") == "home"
ocean = variant.get("style") == "ocean"
# The coloured cap has the same thickness and offset on both tile styles.
BACK_CENTER = 0.84
BACK_DEPTH = 0.54
work = root / "build/virtual"
dest = work / os.getenv("TAKE", "proof")
dest.mkdir(exist_ok=True)
s.render.fps = 30
s.cycles.max_bounces = 3
s.cycles.diffuse_bounces = 1
s.cycles.transparent_max_bounces = 8
s.cycles.use_animated_seed = False
s.view_settings.look = "AgX - Medium High Contrast"
cd.clip_start = 7
cd.clip_end = 1800
cd.lens = 18.0 if variant.get("v19_profile") == "wide" else 21.6
world("fff3df", 0.30)


def tex(a, path, alpha=False, tint=1):
    n = a.node_tree.nodes
    links = a.node_tree.links
    img = n.new("ShaderNodeTexImage")
    img.image = b.data.images.load(str(path), check_existing=True)
    bs = n["Principled BSDF"]
    color = img.outputs[0]
    if tint != 1:
        mix = n.new("ShaderNodeMixRGB")
        mix.blend_type = "MULTIPLY"
        mix.inputs[0].default_value = 1
        mix.inputs[2].default_value = (tint, tint, tint, 1)
        links.new(color, mix.inputs[1])
        color = mix.outputs[0]
    links.new(color, bs.inputs[0])
    if alpha:
        links.new(img.outputs[1], bs.inputs["Alpha"])
    return img


def bump(a, scale, strength, depth):
    n = a.node_tree.nodes
    ln = a.node_tree.links
    noise = n.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = scale
    noise.inputs["Detail"].default_value = 2
    ln.new(n.new("ShaderNodeTexCoord").outputs["Object"], noise.inputs[0])
    m = n.new("ShaderNodeBump")
    m.inputs["Strength"].default_value = strength
    m.inputs["Distance"].default_value = depth
    ln.new(noise.outputs[0], m.inputs["Height"])
    ln.new(m.outputs[0], n["Principled BSDF"].inputs["Normal"])


def contact_patch(coords, seat, t):
    """Fit finger pads to the rounded edges after subdivision, easing in and out."""
    for seat_id, side, tid, start, end in takes:
        if seat != seat_id or t <= start - 0.105 or t >= end + 0.105:
            continue
        strength = ease(start - 0.105, start, t) * (1 - ease(end, end + 0.105, t))
        for k in pair if tid == pair[0] else [tid]:
            p = state(k, t)[2]
            R = rot(p[4]) @ rx(p[3])
            mask = np.sum((coords - p[:3]) ** 2, axis=1) < 18
            v = (coords[mask] - p[:3]) @ R
            ext = np.array([D, B, H]) / 2 - 0.15
            d = np.abs(v) - ext
            outside = np.maximum(d, 0)
            length = np.linalg.norm(outside, axis=1)
            sdf = length + np.minimum(0, d.max(axis=1)) - 0.15
            normal = outside / np.maximum(length[:, None], 1e-6)
            inside = length <= 1e-6
            normal[inside] = np.eye(3)[np.argmax(d[inside], axis=1)]
            normal *= np.sign(v)
            # Blend beyond the contact centre to avoid a sharp ridge.
            blend = np.clip((0.83 - sdf) / 0.43, 0, 1)
            delta = (0.008 - sdf) * strength * blend
            coords[mask] += (normal * delta[:, None]) @ R.T


def human(seat, index):
    j, e, parts, eyes = body(index)
    obs = []
    for kind, v, uv, faces, tt, w, path in parts:
        # Compact referenced vertices, also removing internal rig helpers.
        if seat == 0:
            if kind in ("hair", "eyes", "eyebrows"):
                continue
            faces, tt = zip(
                *[
                    (f, t)
                    for f, t in zip(faces, tt)
                    if v[f, 2].min() < (48 if performance else 54)
                ]
            )
        used, remap = np.unique(np.concatenate(faces), return_inverse=True)
        lookup = np.zeros(len(v), int)
        lookup[used] = np.arange(len(used))
        geo = geom(v[used], [lookup[f].tolist() for f in faces], kind)
        uvs = geo.data.uv_layers.new(name="Map")
        uvs.data.foreach_set("uv", uv[np.concatenate(tt)].astype("f").ravel())
        a = mat("eed6c2", 0, 0.52 if kind != "eyes" else 0.22)
        tex(
            a,
            path,
            kind in ["hair", "eyebrows", "eyes"],
            0.18 if kind == "hair" else 0.90 if kind == "skin" else 1,
        )
        if kind == "hair":
            bump(a, 9, 0.36, 0.06)
            a.node_tree.nodes["Principled BSDF"].inputs[
                "Specular IOR Level"
            ].default_value = 0.16
        if kind == "skin":
            bump(a, 4, 0.14, 0.025)
            a.node_tree.nodes["Principled BSDF"].inputs[
                "Specular IOR Level"
            ].default_value = 0.26
        if kind == "eyes":
            a.node_tree.nodes["Principled BSDF"].inputs[
                "Emission Strength"
            ].default_value = 0.08
            a.node_tree.links.new(
                a.node_tree.nodes["Image Texture"].outputs[0],
                a.node_tree.nodes["Principled BSDF"].inputs["Emission Color"],
            )
        if kind == "clothes":
            bump(a, 6, 0.21, 0.05)
            if seat == 3:
                nodes = a.node_tree.nodes
                links = a.node_tree.links
                gamma = nodes.new("ShaderNodeHueSaturation")
                gamma.inputs["Hue"].default_value = 0.79
                gamma.inputs["Saturation"].default_value = 0.42
                links.new(nodes["Image Texture"].outputs[0], gamma.inputs["Color"])
                links.new(gamma.outputs[0], nodes["Principled BSDF"].inputs[0])
        apply(geo, a)
        if kind in ("skin", "clothes"):
            sub = geo.modifiers.new("Surface", "SUBSURF")
            sub.levels = 1
            sub.render_levels = 1
        aidx = w[used].argsort(axis=1)[:, -4:]
        coeff = np.take_along_axis(w[used], aidx, axis=1)
        coeff /= coeff.sum(axis=1)[:, None]
        obs.append((geo, v[used], aidx, coeff, kind))
    if (index == 2 and seat != 0) if performance else seat == 2:
        specs = b.data.objects.new("acetate", None)
        s.collection.objects.link(specs)
        frame = mat("352522", 0.32, 0.28, 0.3)

        def wire(points, r):
            obj = line(points, frame, r)
            obj.parent = specs

        mid = (eyes[0] + eyes[1]) / 2
        for side in [-1, 1]:
            pts = []
            for theta in np.linspace(0, 2 * pi, 52):
                x = math.copysign(abs(cos(theta)) ** 0.67, cos(theta))
                z = math.copysign(abs(sin(theta)) ** 0.72, sin(theta))
                pts.append(
                    mid
                    + A(
                        [
                            side * (3.38 + 2.62 * x),
                            -2.56 + 0.36 * x,
                            1.74 * z + 0.12 * x,
                        ]
                    )
                )
            wire(pts, 0.124)
            wire(
                [
                    mid + A([side * 6.0, -2.25, 0.90]),
                    mid + A([side * 7.15, 0.6, 1.0]),
                    mid + A([side * 7.5, 9, 0.27]),
                    mid + A([side * 7.42, 11, -1.75]),
                ],
                0.15,
            )
        wire(
            [
                mid + A([x, -2.88, 0.68 - 0.29 * x * x])
                for x in np.linspace(-0.91, 0.91, 8)
            ],
            0.12,
        )

    base_skin = None

    def update(t):
        nonlocal base_skin
        mats = pose(seat, t, j, e)
        if (index == 2 and seat != 0) if performance else seat == 2:
            specs.matrix_world = Matrix(mats[list(rig).index("head")]).to_4x4()
        for geo, vertices, ids, coef, kind in obs:
            v = vertices
            if kind in ["eyes", "skin"]:
                v = v.copy()
                blink = max(
                    0,
                    1
                    - abs((t + (index if performance else seat) * 0.33) % 3.83 - 2.63)
                    / 0.105,
                )
                for eye in eyes:
                    rel = v - eye
                    mask = (
                        (np.abs(rel[:, 0]) < 2.05)
                        & (np.abs(rel[:, 2]) < 1.22)
                        & (rel[:, 1] < 0.1)
                    )
                    if kind == "eyes":
                        mask = v[:, 0] * eye[0] > 0
                        v[mask] = (
                            rel[mask]
                            @ (
                                rot(0.085 * sin(2 * t + seat))
                                @ rx(0.085 + 0.042 * cos(2 * t))
                            ).T
                            + eye
                        )
                    elif blink:
                        v[mask, 2] -= rel[mask, 2] * blink * 0.94
                        v[mask, 1] -= blink * 0.09
            mt = np.einsum("ni,nijk->njk", coef, mats[ids])
            coords = np.einsum("nij,nj->ni", mt[:, :, :3], v) + mt[:, :, 3]
            if kind == "skin" and base_skin is not None:
                old = geo.data
                geo.data = base_skin
                geo.modifiers["Surface"].show_viewport = True
                geo.modifiers["Surface"].show_render = True
                b.data.meshes.remove(old)
                base_skin = None
            geo.data.vertices.foreach_set("co", coords.astype("f").ravel())
            geo.data.update()
            if kind == "skin" and any(
                seat == a and lo - 0.105 < t < hi + 0.105 for a, _, _, lo, hi in takes
            ):
                dg = b.context.evaluated_depsgraph_get()
                mesh = b.data.meshes.new_from_object(geo.evaluated_get(dg))
                pads = np.empty(3 * len(mesh.vertices), dtype="f")
                mesh.vertices.foreach_get("co", pads)
                contact_patch(pads.reshape(-1, 3), seat, t)
                mesh.vertices.foreach_set("co", pads)
                mesh.update()
                base_skin = geo.data
                geo.modifiers["Surface"].show_viewport = False
                geo.modifiers["Surface"].show_render = False
                geo.data = mesh

    return update


def room():
    felt = mat("155c70" if home else "115c51", 0, 0.79)
    bump(felt, 7, 0.32, 0.07)
    resin = mat("211f20", 0.05, 0.3, 0.35)
    black = mat("161519", 0.14, 0.31)
    gold = mat("b08b50", 0.72, 0.26)
    oak = mat("563626", 0.04, 0.39, 0.2)
    bump(oak, 0.34, 0.2, 0.08)
    plaster = mat("e6dfd1", 0, 0.89)
    box((0, 0, -7), (102, 102, 13.4), resin, 3)
    box((0, 0, -0.69), (90, 90, 1.38), felt, 0.67)
    box((0, 0, -48), (42, 42, 69), black, 4)
    for k in range(4):
        T = rot(k * pi / 2)
        for y, z, size, material, r in [
            (47.3, -0.75, (95, 5.7, 2.8), oak, 1.12),
            (44.8, 0.32, (89, 0.22, 0.16), gold, 0.065),
            (49.4, -3, (98, 1, 0.4), gold, 0.18),
            (69, -29, (46, 43, 6), resin, 2.9),
            (87, 0, (45, 6, 58), oak, 2.8),
            (83, 6, (42, 4, 37), resin, 1.8),
        ]:
            box(T @ [0, y, z], size, material, r, (0, 0, k * pi / 2))
        box(T @ [0, 29.3, 0.012], (45, 0.14, 0.024), black, 0, (0, 0, k * pi / 2))
        for x in [-22.5, 22.5]:
            box(T @ [x, 26.8, 0.014], (0.12, 5, 0.028), black, 0, (0, 0, k * pi / 2))
        cyl(T @ [0, 5.1, 0.25], 0.84, 0.17, gold, 0.055, (0, 0, 1))
    cyl((0, 0, 0.08), 7.1, 0.16, black, 0.06, (0, 0, 1))
    ring((0, 0, 0.19), 6.8, 0.08, gold, (0, 0, 1))
    cyl((0, 0, 0.15), 3.6, 0.17, mat("31353a", 0.32, 0.20, 0.6), 0.05, (0, 0, 1))
    for k in range(4):
        cyl(rot(k * pi / 2) @ [0, 5.1, 0.34], 0.63, 0.1, resin, 0.04, (0, 0, 1))
    for i, xy in enumerate(
        [(-39.5, 39.6), (39.5, 39.6)] if performance else [(-34, 37), (34, 37)]
    ):
        ceramic = mat(["d1dbcf", "224e61", "f7f0e1"][i], 0, 0.2, 0.35)
        x, y = xy
        cyl((x, y, 4.5), 3.74, 9, ceramic, 0.36, (0, 0, 1))
        ring((x, y, 9), 3.53, 0.2, ceramic, (0, 0, 1))
        cyl((x, y, 9.01), 3.35, 0.03, mat("683819", 0.15, 0.11), 0, (0, 0, 1))
        ring((x + 3.9, y, 5), 2.45, 0.47, ceramic)
    box((39, 1, 0.45), (6.7, 13, 0.9), resin, 0.43, (0, 0, 0.12))
    box(
        (39, 1, 0.92), (6.45, 12.7, 0.09), mat("11151b", 0.36, 0.11), 0.04, (0, 0, 0.12)
    )
    box((0, 0, -77), (600, 620, 1), oak)
    box((0, 205, 74), (600, 6, 300), plaster)
    for i in (-1, 1):
        box((i * 206, 0, 74), (6, 415, 300), plaster)
    for i in range(-8, 9):
        box((i * 24, 199, -25), (23.7, 4, 102), oak, 0.4)
    box((0, 196, 27), (410, 4, 4), oak, 0.7)
    if home:
        cloth = mat("928578", 0, 0.81)
        bump(cloth, 4, 0.24, 0.06)
        box((-11, 147, -18), (222, 73, 34), cloth, 10)
        box((-11, 175, 16), (215, 19, 62), cloth, 8)
        for x in (-77, -11, 55):
            box((x, 135, 0.8), (65, 52, 13), cloth, 5)
            box((x, 159, 28), (65, 18, 49), cloth, 7, (-0.17, 0, 0))
        for x in (-86, 65):
            box((x, 140, 24), (34, 13, 35), mat("af6b3f"), 5, (-0.3, 0.14, 0.2))
        box((0, 198, 103), (120, 4, 73), oak, 1)
        box((0, 195, 103), (115, 3, 68), mat("18212b", 0.44, 0.23), 0.7)
        cyl((-147, 128, 26), 1.6, 180, gold, normal=(0, 0, 1))
        cyl((-147, 128, 100), 21, 31, mat("e6c69c", emit=0.78), normal=(0, 0, 1))
    for x in () if home else (-65, 0, 65):
        box((x, 197, 94), (51, 3, 87), oak, 0.8)
        box((x, 195, 94), (47, 2, 82), mat("ede5d0"))
        # Layered mountains on rice paper
        cyl((x + 9, 193, 105), 4, 0.4, mat("bb5338"), 0)
        for k, col in enumerate(["a5b5ab", "758f8c", "405d61"]):
            pts = [
                (
                    x - 22 + i,
                    192 - k,
                    89
                    + 6 * sin(i * 0.14 + x + 2 * k)
                    + 2 * sin(i * 0.49 + k)
                    + 0.5 * cos(i * 3.6)
                    - 9 * k,
                )
                for i in range(45)
            ]
            pts.extend([(x + 22, 192 - k, 55), (x - 22, 192 - k, 55)])
            apply(geom(pts, [list(range(len(pts)))]), mat(col), smooth=False)
    for x in (-156, 142):
        for i in range(19):
            box(
                (x + 3.5 * i, 173 + 1.9 * sin(i * 3), 68),
                (4, 6, 265),
                mat("ac9781" if i % 2 else "bda990"),
                1.8,
            )
    box((-199, 16, 88), (2, 158, 146), mat("e9f2ff", emit=2))
    for y in range(-64, 101, 40):
        box((-196, y, 88), (4, 3, 152), resin)
    for i in range(20):
        box((-191, 16, 18 + 7 * i), (8, 161, 0.9), plaster, 0.28, (0, -0.45, 0))
    if variant.get("light") == "warm":
        light((22, 12, 135), (0, 0, 0), 310000, 100, 95, "ffcc87")
        light((-80, -60, 78), (0, 0, 0), 115000, 120, 60, "ffeecf")
        return
    if variant.get("light") == "glare":
        light((2, 86, 94), (0, 0, 0), 135000, 26, 12, "ffffff")
    light((-142, 26, 89), (0, 0, 0), 270000, 75, 76, "daeaff")
    light((24, -8, 164), (0, 0, 0), 145000, 75, 82, "fff0d7")
    light((30, -129, 87), (0, 75, 36), 85000, 96, 84, "fff4e2")
    light((10, 120, 136), (0, 86, 33), 95000, 94, 59, "ffe9d0")


def pieces():
    white = mat("fff8e9", 0, 0.26, 0.19)
    jade = mat("134282" if ocean else "006953", 0, 0.25, 0.28)
    style = variant.get("v19_style")
    if style is not None:
        if style not in ("ink", "ivory"):
            raise ValueError("未知试验牌具")
        jade = mat("84352b" if style == "ink" else "3b405d", 0.3, 0.32, 0.18)
    pool = {}
    out = {}
    for i in table:
        name = code(i)
        if name not in pool:
            tile = box((0, 0, 0), (D, B - 0.38, H), white, 0.155)
            path = work / ("ocean" if ocean else "faces") / (name + ".png")
            if style:
                path = root / "build/v19" / style / (name + ".png")
                if not path.is_file():
                    raise ValueError("缺少 V19 牌面")
            if path.exists():
                a = mat("fff9ea", 0, 0.32, 0.14)
                img = tex(a, path)
                nodes = a.node_tree.nodes
                links = a.node_tree.links
                c = nodes.new("ShaderNodeTexCoord")
                sp = nodes.new("ShaderNodeSeparateXYZ")
                co = nodes.new("ShaderNodeCombineXYZ")
                links.new(c.outputs["Generated"], sp.inputs[0])
                links.new(sp.outputs[0], co.inputs[0])
                links.new(sp.outputs[2], co.inputs[1])
                links.new(co.outputs[0], img.inputs[0])
                bm = nodes.new("ShaderNodeBump")
                bm.inputs["Strength"].default_value = 0.56
                bm.inputs["Distance"].default_value = 0.06
                links.new(img.outputs[0], bm.inputs["Height"])
                links.new(bm.outputs[0], nodes["Principled BSDF"].inputs["Normal"])
                tile.data.materials.append(a)
                for f in tile.data.polygons:
                    if f.normal.y < -0.9:
                        f.material_index = 1
            back = box((0, 0, 0), (D - 0.015, BACK_DEPTH, H - 0.01), jade, 0.15)
            pool[name] = (tile, back)
        else:
            tile, back = (x.copy() for x in pool[name])
            for o in (tile, back):
                s.collection.objects.link(o)
        out[i] = (tile, back)
    return out


room()
tiles = pieces()
players = [human(i, j) for i, j in enumerate(variant.get("cast", range(4)))]


def animate(t):
    for act in players:
        act(t)
    for i, objects in tiles.items():
        seat, region, p = state(i, t)
        T = rot(p[4]) @ rx(p[3])
        for o, off in zip(objects, [-0.19, BACK_CENTER]):
            o.location = p[:3] + T[:, 1] * off
            o.rotation_euler = Matrix(T).to_euler()
    pos, T = pov(t)
    cam.location = pos
    cam.rotation_euler = Matrix(T).to_euler()
    b.context.view_layer.update()


if __name__ == "__main__":
    for frame in map(
        int, os.getenv("FRAMES", "0,72,116,144,197,234,278,367,420").split(",")
    ):
        path = dest / f"{frame:04d}.jpg"
        if shutil.disk_usage(dest).free < 16 * 1024**3:
            raise RuntimeError("disk reserve")
        start = time.time()
        animate(frame / 30)
        s.render.filepath = str(path)
        b.ops.render.render(write_still=True)
        print("FRAME", frame, time.time() - start, flush=True)
