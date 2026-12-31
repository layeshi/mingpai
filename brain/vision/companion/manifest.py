"""Wall-level C1 splits. Only this module handles locked selection metadata."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

from brain.vision.tiles import event_audit, v23_trials

ROOT = event_audit.ROOT
BLIND = ROOT / "build/v23/blind"
BASELINE = ROOT / "build/v22/01-baseline/baseline.json"
COHORTS = ("A", "B", "C_heldout_24")
LOCK_FIELDS = {"clip", "group", "wall", "rule", "video_path", "locked"}


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def require_unlocked(game):
    """Reject a locked entry before touching even the input video or cache."""
    if game.get("locked") or game.get("rule") != "cs-v1":
        raise ValueError("expected unlocked cs-v1 game")
    for key in ("video_path", "events_path", "frames_path", "tracks_path"):
        path = Path(game[key]).resolve()
        _require(path.is_relative_to(ROOT / "build") and not path.is_relative_to(BLIND),
                 "out-of-scope input")


def _locked_games(include_paths, excluded):
    # v23_blind.validate assigns cs-v1 to even slots. Settings contain
    # render parameters, not rules. Never call the original blind validator.
    rows = json.loads((BLIND / "selection.json").read_bytes())
    slots = {(g, s) for g in ("rounds", "repeat") for s in range(8)}
    slots.update(("stress", s) for s in (0, 2, 5, 1))
    _require(len(rows) == len(slots) and {(r["group"], r["slot"]) for r in rows} == slots,
             "unexpected blind selection")
    games = []
    for row in rows:
        if row["slot"] % 2:
            continue
        group, clip, wall = row["group"], row["clip"], row["wall"]
        _require(re.fullmatch("[a-f0-9]{16}", clip) and re.fullmatch("[a-f0-9]{64}", wall)
                 and wall not in excluded and row.get("parent_wall", wall) == wall,
                 "invalid or reused blind wall")
        folder = BLIND / group / clip
        settings = folder / "settings.json"
        video = folder / "video.mp4"
        _require(settings.resolve() == settings and video.resolve() == video and video.is_file(),
                 "missing or redirected blind input")
        raw = settings.read_bytes()
        _require(hashlib.sha256(raw).hexdigest() == row["settings"]
                 and json.loads(raw)["format"] == [1024, 576, 5], "blind settings mismatch")
        games.append(dict(clip=clip, group=group, rule="cs-v1", wall=wall,
                          video_path=str(video) if include_paths else None, locked=True))
    return games


def validate_disjoint(manifest):
    """Fail closed on substitution, duplicate walls, missing files or label exposure."""
    train, vision, dev, blind = (manifest[k] for k in
                                 ("TRAIN_CAL_CS", "TRAIN_CAL_VISION", "DEV_CS", "BLIND_CS"))
    pool, extra = map(set, (manifest["pool_walls"], manifest["v07_train"]))
    _require(len(pool) == len(manifest["pool_walls"]) == 170
             and len(extra) == len(manifest["v07_train"]) == 20,
             "unexpected source wall count")
    for games, n in ((train, 50), (vision, 106), (dev, 36), (blind, 10)):
        _require(len(games) == len({g["wall"] for g in games}) ==
                 len({g["clip"] for g in games}) == n, "split count or duplicate")
    _require(all(set(g) == LOCK_FIELDS and g["locked"] is True for g in blind),
             "blind lock or metadata violation")
    _require(all(g["rule"] == "cs-v1" for g in train + dev + blind)
             and train == [g for g in vision if g["rule"] == "cs-v1"]
             and all(g["cohort"] == "C_train_cal" and g["rule"] in ("cs-v1", "sc-v1")
                     for g in vision), "wrong rule or training split")
    _require(Counter(g["cohort"] for g in dev) == dict(zip(COHORTS, (10, 10, 16))),
             "development cohort counts")
    for games, regular, stress in ((train, 34, 16), (dev, 30, 6), (blind, 8, 2)):
        _require(Counter("regular" if g["group"] in ("rounds", "repeat") else g["group"]
                         for g in games) == {"regular": regular, "stress": stress},
                 "regular/stress counts")
    a, b, c = ({g["wall"] for g in games} for games in (vision, dev, blind))
    _require(a | b <= pool and not (a & b or (pool | extra) & c or pool & extra),
             "wall overlap or substitution")
    for game in train + dev:
        require_unlocked(game)
        folder = Path(game["video_path"]).parent
        _require(folder.name == game["clip"] and Path(game["video_path"]).name == "video.mp4"
                 and Path(game["events_path"]) == folder / "events.json"
                 and Path(game["frames_path"]) in (folder / "frames.jsonl", folder / "frames.jsonl.gz")
                 and Path(game["tracks_path"]) == ROOT / game["observations"]["path"],
                 "mismatched video, labels or tracks")
        for k in ("video_path", "events_path", "frames_path", "tracks_path"):
            path = Path(game[k])
            _require(path.is_file(), f"missing {k}: {path}")


def load_manifest(include_blind_paths=False):
    """Opting in exposes only the locked MP4 pathname, never any answers."""
    ref = event_audit.load_baseline()
    baseline = event_audit.read(BASELINE)["by_wall"]
    _require(len(baseline) == 170 and set(baseline) == {g["wall"] for g in ref},
             "source walls changed")
    split, excluded = v23_trials.partitions(ref)
    for game in ref:
        cached = baseline[game["wall"]]
        _require(all(cached[k] == game[k] for k in ("cohort", "clip", "rule", "group", "viewer"))
                 and cached["turns"] == len(game["turns"])
                 and cached["deadlines"] == [t["frame"] for t in game["turns"]],
                 "baseline metadata or turn drift")
        game["observations"] = cached["observations"]
    sources = v23_trials.d.sources(ref)
    vision, dev = [], []
    for game in ref:
        wall, clip = game["wall"], game["clip"]
        training = wall in split["C_train_cal"]
        if not training and game["rule"] != "cs-v1":
            continue
        cohort = game["cohort"]
        if cohort == "C":
            cohort = "C_train_cal" if training else "C_heldout_24"
            _require(wall in split[cohort], "unknown C wall")
        video, tracks, profile = sources[clip]
        folder = video.parent
        frames = folder / "frames.jsonl"
        if not frames.is_file():
            frames = folder / "frames.jsonl.gz"
        entry = dict(clip=clip, wall=wall, cohort=cohort, group=game["group"],
                     rule=game["rule"], viewer=game["viewer"], locked=False,
                     turns=[{"frame": t["frame"]} for t in game["turns"]],
                     observations=game["observations"], profile=profile,
                     video_path=str(video), tracks_path=str(tracks),
                     events_path=str(folder / "events.json"), frames_path=str(frames))
        (vision if training else dev).append(entry)
    manifest = dict(TRAIN_CAL_VISION=vision,
                    TRAIN_CAL_CS=[g for g in vision if g["rule"] == "cs-v1"],
                    DEV_CS=dev, v07_train=excluded["v07_train"], pool_walls=sorted(baseline),
                    BLIND_CS=_locked_games(include_blind_paths, set(excluded["walls"])))
    validate_disjoint(manifest)
    return manifest
