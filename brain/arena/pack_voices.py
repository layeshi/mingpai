"""Pack the supplied male/female WAV sets for the local live table."""

import argparse
import subprocess
import sys
import wave
from array import array
from io import BytesIO
from math import sqrt
from pathlib import Path
from zipfile import ZipFile

PACKS = {"zh": "mandarin", "cs": "changsha", "sc": "sichuan"}
# Keep the table's tile codes (W, B, T), not the source archive's T, B, W order.
LABELS = [n + suit for suit in "万筒条" for n in "一二三四五六七八九"]
LABELS += [
    "东风",
    "南风",
    "西风",
    "北风",
    "红中",
    "发财",
    "白板",
    "碰",
    "杠",
    "胡",
    "自摸",
    "刮风",
    "下雨",
]
RATE = 24000
SLOT_BYTES = RATE * 2
PAD = bytes(480 * 2)


def clip(archive, name):
    with wave.open(BytesIO(archive.read(name)), "rb") as wav:
        if (
            wav.getparams()[:3] != (1, 2, RATE)
            or not 0 < wav.getnframes() <= RATE - 960
        ):
            raise ValueError(f"{name} 需要 24 kHz、16 位单声道，时长不超过 0.96 秒")
        data = wav.readframes(wav.getnframes())
        if len(data) != wav.getnframes() * 2:
            raise ValueError(f"{name} 音频不完整")
    samples = array("h", data)
    if sys.byteorder != "little":
        samples.byteswap()
    peak = max(map(abs, samples))
    if not peak:
        raise ValueError(f"{name} 只有静音")
    # One fixed gain per recording. Preserve the original pitch, pace and inflection.
    rms = sqrt(sum(s * s for s in samples) / len(samples))
    gain = min(5000 / rms, 30000 / peak)
    out = array("h", (round(s * gain) for s in samples))
    if sys.byteorder != "little":
        out.byteswap()
    return (PAD + out.tobytes()).ljust(SLOT_BYTES, b"\0")


def pack(path):
    audio = bytearray()
    with ZipFile(path) as archive:
        for voice in ("male", "female"):
            files = {}
            for name in archive.namelist():
                if not name.startswith(voice + "/") or not name.endswith(".wav"):
                    continue
                label = Path(name).stem.split("_", 1)[-1]
                if label in files:
                    raise ValueError(f"{path.name} {voice} 重复的录音 {label}")
                files[label] = name
            missing = set(LABELS) - files.keys()
            if missing:
                raise ValueError(
                    f"{path.name} {voice} 缺少 {'、'.join(sorted(missing))}"
                )
            for label in LABELS:
                audio.extend(clip(archive, files[label]))
    return audio


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="存放三个原始 ZIP 的目录")
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).parent / "web/voices"
    )
    args = parser.parse_args()
    packs = {
        code: pack(args.directory / f"{name}_mahjong_audio_pack.zip")
        for code, name in PACKS.items()
    }
    args.output.mkdir(parents=True, exist_ok=True)
    for code, audio in packs.items():
        target = args.output / f"{code}.mp3"
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-f",
                "s16le",
                "-ar",
                str(RATE),
                "-ac",
                "1",
                "-i",
                "pipe:0",
                "-c:a",
                "libmp3lame",
                "-q:a",
                "0",
                str(target),
            ],
            input=audio,
            check=True,
        )
        print(f"{target}  男声、女声各 {len(LABELS)} 条")


if __name__ == "__main__":
    main()
