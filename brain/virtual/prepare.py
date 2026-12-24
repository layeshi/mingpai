"""Install only the pinned CC0 data packs, locally under build/virtual/assets."""

import hashlib
import json
import subprocess
import zipfile
from pathlib import Path

dest = Path(__file__).resolve().parents[2] / "build/virtual/assets"
mpfb = "30c159e4632ce72a6c0c6ec9650987cf432608cc"
mh = "https://files2.makehumancommunity.org/asset_packs/makehuman_system_assets/makehuman_system_assets_cc0.zip"
packs = {
    "mpfb": (
        f"https://codeload.github.com/makehumancommunity/mpfb2/zip/{mpfb}",
        "0d7635f635630c36c64b6b3cf3b4ec86e01a045d800a9ea1a8564a35238c95f0",
        "mpfb2-master",
    ),
    "mh": (
        mh,
        "93368a24606a9a1dda0b9bff39b7e00b00d50e8784f02f20d5692e8262ed2254",
        "system",
    ),
}


def prepare():
    dest.mkdir(parents=True, exist_ok=True)
    for name, (url, signature, directory) in packs.items():
        local = dest / (name + ".zip")
        if not local.exists():
            partial = local.with_suffix(".part")
            subprocess.run(
                [
                    "curl",
                    "--fail",
                    "--location",
                    "--retry",
                    "3",
                    "--continue-at",
                    "-",
                    "--output",
                    str(partial),
                    url,
                ],
                check=True,
            )
            partial.replace(local)
        with zipfile.ZipFile(local) as z:
            digest = hashlib.sha256()
            files = []
            for key in sorted(z.namelist()):
                if key.endswith("/"):
                    continue
                if name == "mpfb" and "/src/mpfb/data/" not in key:
                    continue
                relative = key.partition("/")[2] if name == "mpfb" else key
                target = dest / directory / relative
                if not target.resolve().is_relative_to((dest / directory).resolve()):
                    raise ValueError("unsafe asset path")
                digest.update(relative.encode() + b"\0" + z.read(key))
                files.append((key, target))
            if digest.hexdigest() != signature:
                raise ValueError(f"Unexpected asset pack contents: {local}")
            for key, target in files:
                data = z.read(key)
                if not target.exists() or target.read_bytes() != data:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(data)
            print(name, len(files), "assets checked")
    licenses = json.loads(
        (dest / "system/packs/makehuman_system_assets.json").read_text()
    )
    assert all(item["license"] == "CC0" for item in licenses.values())


if __name__ == "__main__":
    prepare()
