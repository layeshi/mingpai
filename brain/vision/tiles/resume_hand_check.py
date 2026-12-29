"""Re-evaluate optional crop witnesses from pixel-identical, already opened clips."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
from assessment import read as load
from predict import Reader
from resume_hand import ResumeHand, local_read
from resume_score import jobs, predict, score, signals_for


def check(item):
    signals, job = signals_for(item)
    cap = cv2.VideoCapture(str(job / "video.mp4"))
    reader = Reader()
    h = ResumeHand()
    frames = []
    actions = []
    hints = []
    try:
        for n, raw in enumerate(signals.splitlines()):
            assert cap.grab()
            row = json.loads(raw)
            assert row["frame"] == n

            def read(t):
                ok, img = cap.retrieve()
                assert ok
                return local_read(img, reader, t)

            after = h.step(row, read)
            if after is not row:
                actions.append(n)
                hints.append(after["memory"]["turn"]["edgeHint"])
                raw = json.dumps(after, separators=(",", ":")).encode()
            frames.append(raw)
    finally:
        cap.release()
    if not actions:
        return None
    data = predict(b"\n".join(frames), ["resume"])
    assert data == predict(signals, ["resume"]), "边缘提示改变了牌谱或建议输入"
    r = score(job, data)
    print(r["seed"], actions, flush=True)
    # Match the proposed glyph to the last real draw only after decisions
    # have been sealed. These labels remain solely in the diagnostic.
    events = load(job / "plan.json")["events"]
    for hint in hints:
        previous = [
            e
            for e in events
            if e["seat"] == r["viewer"]
            and e["action"] in ("DRAW", "PLAY", "CHI", "PENG")
            and e["time"] <= hint["ms"] / 1000
        ]
        prior = previous[-1] if previous else None
        hint["draw"] = prior["code"] if prior and prior["action"] == "DRAW" else None
    return {"seed": r["seed"], "actions": actions, "hints": hints, "result": r}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--summary", type=Path)
    args = cli.parse_args()
    cv2.setNumThreads(1)
    by_seed = {
        g["seed"]: g for g in json.loads((args.folder / "games.json").read_text())
    }
    with ThreadPoolExecutor(max_workers=3) as pool:
        changes = list(filter(None, pool.map(check, jobs())))
    for x in changes:
        a = by_seed[x["seed"]]
        b = x["result"]
        for old, new in zip(a["turns"], b["turns"], strict=True):
            assert old["frame"] == new["frame"]
            assert old["resume"] == new["resume"], (a["seed"], old["frame"])
    (args.folder / "hand.json").write_text(
        json.dumps(changes, ensure_ascii=False, indent=2) + "\n"
    )
    if args.summary:
        args.summary.write_text(
            json.dumps(
                [{k: x[k] for k in ("seed", "actions", "hints")} for x in changes],
                indent=2,
            )
            + "\n"
        )
