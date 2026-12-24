"""Check the finished shot independently against the regional judge and video timestamps."""

import json
import sys
import subprocess
import hashlib
import numpy as np
import cv2
from motion import root, fixture, code, rot, rx, D, H, B

sys.path.insert(0, str(root / "brain/arena"))
from live_table import judge, present

output = root / "outputs/virtual-table"
half = np.array([D, B, H]) * 0.5


def boxes(tiles):
    # SAT, with possible contacts narrowed to circumsphere pairs first.
    pos = np.array([p["xyz_cm"] for p in tiles])
    axis = np.array([(rot(o) @ rx(a)).T for a, o in (p["rx_rz_rad"] for p in tiles)])
    bottom = pos[:, 2] - abs(axis[:, :, 2]) @ half
    assert min(bottom) > -0.002, ("below table", np.argmin(bottom), min(bottom))
    delta = pos[:, None] - pos[None, :]
    i, j = np.where(np.triu((delta**2).sum(2) < 4 * (half @ half), k=1))
    cross = np.cross(axis[i, :, None, :], axis[j, None, :, :]).reshape(len(i), 9, 3)
    test = np.concatenate([axis[i], axis[j], cross], axis=1)
    length = np.linalg.norm(test, axis=2)
    widths = sum(abs(test @ axis[k].transpose(0, 2, 1)) @ half for k in [i, j])
    overlap = widths - abs((delta[i, j, None, :] * test).sum(2))
    overlap[length < 1e-4] = 100
    depth = (overlap / np.maximum(1e-6, length)).min(1)
    return [
        (int(i[k]), int(j[k]), round(float(depth[k] * 10), 3))
        for k in np.where(depth > 0.01)[0]
    ]


def logic(binary):
    prev = None
    reference = {}
    for step in range(11):
        opts = fixture["moves"][step - 1] if step else None
        raw = judge(
            binary, "cs", fixture["wall"], fixture["moves"][: max(0, step - 1)], opts
        )
        prev = present(prev, raw)
        if step in (7, 8, 9, 10):
            reference[step] = prev
    times = {0: 7, 170: 8, 310: 9, 449: 10}

    def to_number(c):
        return "WBT".index(c[0]) * 9 + int(c[1]) - 1

    records = 0
    hidden_exposures = 0
    seen = {}
    collision = []
    for frame, line in enumerate((output / "frames.jsonl").open()):
        data = json.loads(line)
        assert data["frame"] == frame and abs(data["t_ms"] - frame * 1000 / 30) < 0.001
        tiles = data["tiles"]
        assert len(tiles) == 108
        assert [p["id"] for p in tiles] == list(range(108))
        assert all(
            code(p["id"]) == p["code"] and 0 <= p["visible"] <= p["in_frame"] <= 80
            for p in tiles
        )
        assert sum(p["zone"] == "wall" for p in tiles) == 52
        hidden_exposures += sum(
            p["surface"] == "face"
            and p["visible"] > 0
            and (p["zone"] == "wall" or (p["zone"] == "hand" and p["seat"] != 0))
            for p in tiles
        )
        collision.extend((frame, *r) for r in boxes(tiles))
        records += len(tiles)
        if frame in times:
            step = times[frame]
            board = reference[step]
            for seat in range(4):
                for zone, key in [("hand", "hands"), ("river", "rivers")]:
                    actual = sorted(
                        to_number(p["code"])
                        for p in tiles
                        if p["seat"] == seat and p["zone"] == zone
                    )
                    assert actual == sorted(board[key][seat]), (
                        frame,
                        seat,
                        zone,
                        actual,
                        board[key][seat],
                    )
            assert sorted(p["id"] for p in tiles if p["zone"] == "meld") == (
                [10, 11, 49] if step >= 9 else []
            )
            assert board["packs"][0] == ([[2, 8]] if step >= 9 else [])
        if frame in (0, 72, 170, 215, 310, 430, 449):
            seen[frame] = dict(
                north_W9_visible=tiles[49]["visible"],
                north_W9_surface=tiles[49]["surface"],
                east_hand_visible=sum(
                    p["zone"] == "hand"
                    and p["seat"] == 0
                    and p["visible"] > 0
                    and p["surface"] == "face"
                    for p in tiles
                ),
            )
    assert records == 450 * 108
    contacts = json.loads((root / "build/virtual/contacts.json").read_text())
    assert len(contacts) == 450
    reach = [x["min_mm"] for r in contacts for x in r["grasp"]]
    assert len(reach) == 181
    assert not collision and hidden_exposures == 0 and max(map(abs, reach)) <= 1
    return dict(
        records=records,
        hidden_face_exposures=hidden_exposures,
        reference=times,
        observed=seen,
        box_overlap_gt_0_1mm=len(collision),
        examples=collision[:10],
        grasp_samples=len(reach),
        nearest_vertex_mm=[min(reach), max(reach)],
    )


def probe(video):
    meta = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_streams",
                "-show_entries",
                "frame=best_effort_timestamp_time",
                "-of",
                "json",
                video,
            ]
        )
    )
    assert len(meta["streams"]) == 1
    v = meta["streams"][0]
    assert (
        v["codec_name"] == "h264"
        and v["width"] == 1920
        and v["height"] == 1080
        and v["r_frame_rate"] == "30/1"
    )
    times = np.array([float(r["best_effort_timestamp_time"]) for r in meta["frames"]])
    assert len(times) == 450 and np.max(np.abs(times - np.arange(450) / 30)) < 1e-5
    cap = cv2.VideoCapture(str(video))
    prev = None
    delta = []
    count = 0
    brightness = []
    # Verify projection against actual decoded pixels, independent of the judge.
    # This uses the expected tile as a template and does not test recognition.
    refs = {
        p.stem: cv2.resize(
            cv2.imread(str(p), cv2.IMREAD_GRAYSCALE),
            (24, 33),
            interpolation=cv2.INTER_AREA,
        )[2:-2, 2:-2]
        for p in (root / "build/virtual/faces").glob("*.png")
    }
    labels = iter((output / "frames.jsonl").read_text().splitlines())
    correlations = []
    matched_frames = set()
    while True:
        ok, im = cap.read()
        if not ok:
            break
        for tile in json.loads(next(labels))["tiles"]:
            if tile["visible"] != 80 or tile["surface"] != "face":
                continue
            quad = np.float32(tile["quad_px"])
            if cv2.contourArea(quad) < 1200:
                continue
            M = cv2.getPerspectiveTransform(
                quad, np.float32([[0, 0], [23, 0], [23, 32], [0, 32]])
            )
            crop = cv2.cvtColor(
                cv2.warpPerspective(im, M, (24, 33)), cv2.COLOR_BGR2GRAY
            )[2:-2, 2:-2]
            correlations.append(
                cv2.matchTemplate(crop, refs[tile["code"]], cv2.TM_CCOEFF_NORMED).item()
            )
            matched_frames.add(count)
        gray = cv2.cvtColor(
            cv2.resize(im, (320, 180), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY
        )
        brightness.append(float(gray.mean()))
        if prev is not None:
            delta.append(float(cv2.absdiff(gray, prev).mean()))
        count += 1
        prev = gray
    cap.release()
    assert correlations and min(correlations) > 0.50, "check face and frame alignment"
    assert (
        count == 450
        and min(brightness) > 10
        and max(brightness) < 245
        and min(delta) > 0
    )
    return dict(
        duration=float(v["duration"]),
        frames=count,
        pts_max_error_ms=round(float(1000 * max(abs(times - np.arange(450) / 30))), 6),
        gray_minmax=[round(min(brightness), 2), round(max(brightness), 2)],
        largest_change_frame=int(np.argmax(delta) + 1),
        face_alignment=dict(
            frames=len(matched_frames),
            samples=len(correlations),
            ncc_min=round(min(correlations), 4),
            ncc_median=round(float(np.median(correlations)), 4),
        ),
    )


if __name__ == "__main__":
    report = logic(sys.argv[1])
    if "--labels" not in sys.argv:
        report["video"] = probe(output / "changsha.mp4")
        report["sha256"] = {
            f: hashlib.sha256((output / f).read_bytes()).hexdigest()
            for f in ("changsha.mp4", "frames.jsonl", "events.json")
        }
        (output / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False))
