"""Sample consented local clips into session-isolated annotation queues. No camera/network."""

import argparse
import hashlib
import json
from pathlib import Path
import re

import cv2


def extract(video, root, session, source, consent, interval):
    if not re.fullmatch(r"[a-zA-Z0-9_-]{3,48}", session) or not video.is_file():
        raise ValueError("需要本地文件和脱敏场次编号")
    if source not in ("synthetic", "phone", "replay", "glasses") or interval < 1:
        raise ValueError("来源或间隔无效")
    if source != "synthetic" and not consent:
        raise ValueError("先取得独立留存授权并提供授权编号")
    # A single session can have several cameras. Every clip and crop inherits its split.
    group = int(hashlib.sha256(session.encode()).hexdigest()[:8], 16) % 10
    split = "development" if group < 6 else "validation" if group < 8 else "sealed"
    with video.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    root.mkdir(exist_ok=True, parents=True, mode=0o700)
    with (root / (digest + ".session")).open("x") as lock:
        lock.write(session)
    dest = root / split / session / digest
    dest.mkdir(parents=True)
    stream = cv2.VideoCapture(str(video.resolve()))
    try:
        n = 0
        with (dest / "labels.jsonl").open("x") as out:
            while True:
                ok, image = stream.read()
                if not ok:
                    break
                if n % interval == 0:
                    name = f"{n:06}.png"
                    if not cv2.imwrite(str(dest / name), image):
                        raise OSError("无法写入样本")
                    item = dict(
                        source=source,
                        session=session,
                        split=split,
                        consent=consent,
                        frame=n,
                        file=name,
                        ms=stream.get(cv2.CAP_PROP_POS_MSEC),
                        truth=None,
                        review=None,
                    )
                    print(json.dumps(item), file=out)
                n += 1
        if not n:
            raise ValueError("无可解码帧")
        return dest
    finally:
        stream.release()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("video", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("session")
    p.add_argument("source", choices=["phone", "replay", "glasses", "synthetic"])
    p.add_argument("--consent")
    p.add_argument("--interval", type=int, default=5)
    print(extract(**vars(p.parse_args())))
