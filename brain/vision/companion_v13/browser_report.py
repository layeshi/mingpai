"""Check Chrome's exported timing trace against actions only after playback."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from brain.vision.companion_viewer import source
from .studio import check, read


def summarize(export, labels):
    frames, cues = export["frames"], export["cues"]
    events, seat = labels["events"], labels["config"]["seat"]
    fps = labels["video"]["format"][2]
    check(fps == 5 and len(frames) == labels["video"]["frames"] > 1, "wrong playback length")
    check([f["i"] for f in frames] == list(range(len(frames))) and
          all(b["at"] > a["at"] for a, b in zip(frames, frames[1:])), "broken frame sequence")
    check([c["start"] for c in cues] == sorted(set(c["start"] for c in cues)), "duplicate/out-of-order cues")
    landings = []
    windows = []
    for i, e in enumerate(events):
        if e["action"] == "DRAW" and e["seat"] == seat and i+1 < len(events):
            windows.append(("supplement", math.ceil(e["time"]*fps), math.ceil(events[i+1]["time"]*fps), None))
        if e["action"] != "PLAY":
            continue
        landed = math.ceil(e["end"]*fps)
        if e["seat"] == seat:
            landings.append(landed)
            windows.append(("play", math.ceil(events[i-1]["time"]*fps), math.ceil(e["time"]*fps), None))
        else:
            windows.append(("call", landed-1, math.ceil(events[i+1]["time"]*fps),
                            ((e["seat"]-seat)%4, e["code"])))
    observations = []
    for cue in cues:
        kind, start = cue["kind"], cue["start"]
        displayed = "displayedAt" in cue
        check(displayed != ("droppedAt" in cue), "missing/ambiguous presentation outcome")
        outcome = cue["displayedAt"] if displayed else cue["droppedAt"]
        check(cue["requestedAt"] <= cue["generatedAt"] <= cue["receivedAt"] <= outcome,
              "invalid request timing")
        check(displayed == frames[start]["lens"], "page and displayed cue disagree")
        if displayed:
            check(cue["withdrawnAt"] >= outcome, "withdrawal predates display")
        origin = (cue["seat"], cue["tile"]) if kind == "call" else None
        match = next((w for w in windows if w[0] == kind and w[1] <= start < w[2] and w[3] == origin), None)
        if match:
            windows.remove(match)
        # Compare to the next physical action on the displayed frame sequence.
        # This cannot establish latency from a real camera or user reaction time.
        stop = frames[match[2]]["at"] if match else None
        observations.append(dict(kind=kind, start=start, tile=cue.get("tile"), shown=displayed,
                                 end_frame=match[2] if match else None,
                                 request_to_outcome_ms=outcome-cue["requestedAt"],
                                 visible_ms=cue["withdrawnAt"]-outcome if displayed else None,
                                 remaining_ms=stop-outcome if stop and displayed else None,
                                 still_shown_ms=max(0, cue["withdrawnAt"]-stop) if stop and displayed else None))
    times = [f["ms"] for f in frames]
    return dict(clip=export["clip"], app=export["app"], backend=export["backend"],
                frames=len(frames), fps=round((len(frames)-1)*1000/(frames[-1]["at"]-frames[0]["at"]), 3),
                mean_ms=round(float(np.mean(times)), 2), p95_ms=round(float(np.percentile(times, 95)), 2),
                over_200=sum(x>200 for x in times), shown=sum(o["shown"] for o in observations),
                total=len(cues), landings=landings, residual=[f for f in landings if frames[f]["lens"]],
                unmatched=[o["start"] for o in observations if o["kind"] != "look" and o["end_frame"] is None],
                cues=observations)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+")
    args = parser.parse_args()
    from .viewer import development_clips
    source.CLIPS.update(development_clips())
    results = []
    for path in args.files:
        data = read(path)
        results.append(summarize(data, read(source.video(data["clip"]).with_name("events.json"))))
    print(json.dumps(results, indent=2))
