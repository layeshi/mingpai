"""V16. Verify and seal all 24 x 3 predictions before opening any answers."""

import argparse
import gzip
import hashlib
import json
import shutil
import tempfile
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

from action_audit import audit as deliveries
from assessment import ROOT, check_meta, read, run, saved
from blind import digest, fingerprint, predict, verify
from check_assessment import crosscheck
from claim_audit import scores
from reconcile_audit import require
from reconcile_report import difference
from recovery_audit import evaluate, summarize
from version_report import render

GROUPS = {"rounds": "常规第一批", "repeat": "常规第二批", "stress": "专项"}
OBSERVERS = {"baseline": "v14", "previous": "v15c", "current": "v16"}
SOURCES = ROOT / "brain/evidence/vision-recovery"


def guard():
    for line in (SOURCES / "frozen.sha256").read_text().splitlines():
        require(digest(ROOT / line[66:]) == line[:64], "冻结后文件有变化 " + line[66:])


def jobs(root):
    groups = {
        k: sorted(p for p in (root / k).glob("????????????????") if p.is_dir())
        for k in GROUPS
    }
    require(
        all(len(g) == 8 for g in groups.values())
        and len({p.name for g in groups.values() for p in g}) == 24,
        "三组录像必须各八盘且编号独立",
    )
    return groups


def checked(video, folder, version):
    receipt = read(folder / "receipt.json")
    with gzip.open(folder / "tracks.jsonl.gz", "rb") as stream:
        hashed = hashlib.file_digest(stream, "sha256").hexdigest()
    require(
        receipt["input"] == digest(video)
        and receipt["profile"] == version
        and receipt["observer"] == fingerprint(profile=version)
        and receipt["output"] == hashed,
        f"封存预测与录像或程序不一致 {video} {version}",
    )
    return receipt


def predict_one(root, j, sub, version):
    folder = root / "sealed" / sub / j.name
    video = j / "video.mp4"
    if folder.exists():
        return checked(video, folder, version)
    guard()
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        work = Path(tmp)
        pred = work / "raw"
        predict(video, pred, version)
        receipt = verify(video, pred)
        guard()
        archive = work / "archive"
        archive.mkdir()
        shutil.copyfile(pred / "receipt.json", archive / "receipt.json")
        with (
            (pred / "tracks.jsonl").open("rb") as source,
            gzip.open(archive / "tracks.jsonl.gz", "wb", compresslevel=4) as dest,
        ):
            shutil.copyfileobj(source, dest)
        require(checked(video, archive, version) == receipt, "压缩归档不符")
        archive.rename(folder)
        print(time.ctime(), j.name, version, receipt["output"], flush=True)
    return receipt


def verify_seal(root):
    guard()
    all_rows = {}
    videos = set()
    outputs = {v: set() for v in OBSERVERS.values()}
    for name, group in jobs(root).items():
        all_rows[name] = []
        for j in group:
            rec = {}
            for sub, version in OBSERVERS.items():
                r = checked(j / "video.mp4", root / "sealed" / sub / j.name, version)
                rec.setdefault("input", r["input"])
                require(r["input"] == rec["input"], "三版录像不一致")
                rec[version] = r["output"]
                outputs[version].add(r["output"])
            videos.add(rec["input"])
            all_rows[name].append(dict(rec, clip=j.name))
    require(
        len(videos) == 24 and all(len(a) == 24 for a in outputs.values()),
        "录像或同一版本预测出现重复",
    )
    return all_rows


def predict_all(root, wait=False):
    guard()
    queue = [j for group in jobs(root).values() for j in group]
    while queue:
        for j in queue:
            if not (j / "video.mp4").is_file():
                continue
            for sub, v in OBSERVERS.items():
                predict_one(root, j, sub, v)
            queue.remove(j)
            break
        else:
            require(wait, "尚有录像未生成")
            time.sleep(15)
    seal = verify_seal(root)
    dest = root / "sealed-predictions.json"
    if dest.exists():
        require(read(dest) == seal, "已有不同的封存清单")
    else:
        with dest.open("x") as fp:
            json.dump(seal, fp, indent=2)
    print(time.ctime(), "三组共 72 份预测全部通过校验", flush=True)


def check_split(groups):
    selected = read(SOURCES / "splits.json")
    require(not selected["overlap"] and selected["prior"] == 155, "历史去重记录不完整")
    walls = set()
    for name, group in groups.items():
        allowed = {x["wall"]: x for x in selected["groups"][name]}
        require(len(allowed) == 8, "预登记样本数量不符")
        for j in group:
            plan, spec, _, wall, full = check_meta(j)
            require(
                full and wall not in walls and wall in allowed,
                "重复、截断或未预登记牌墙",
            )
            walls.add(wall)
            agreed = allowed[wall]
            require(
                all(agreed[k] == plan["config"][k] for k in ("seat", "rule", "seed"))
                and spec["format"] == [1024, 576, 5]
                and agreed["frames"] == spec["frames"]
                and agreed["glances"] == plan.get("glances", []),
                "机位、时长或规则改变",
            )
    require(sorted(walls) == selected["new_games"], "新墙清单不符")


def restore_labels(root):
    """Only restore byte-identical render files once all receipts have passed."""
    seal = verify_seal(root)
    require(seal == read(root / "sealed-predictions.json"), "完整封存清单不符")
    for group in jobs(root).values():
        for j in group:
            raw = j / "frames.jsonl"
            archive = j / "frames.jsonl.gz"
            if archive.is_file():
                with gzip.open(archive, "rb") as fp:
                    hashed = hashlib.file_digest(fp, "sha256").hexdigest()
                if not raw.is_file():
                    with tempfile.TemporaryDirectory(dir=j) as d:
                        part = Path(d) / "frames"
                        with gzip.open(archive, "rb") as src, part.open("xb") as dst:
                            shutil.copyfileobj(src, dst)
                        require(digest(part) == hashed, "标注解压校验失败")
                        part.rename(raw)
                require(digest(raw) == hashed, "已有标注字节不一致")
            require(raw.is_file(), "缺少逐帧标注")
    return seal


def unpack(root, job, sub, folder):
    folder.mkdir()
    src = root / "sealed" / sub / job.name
    shutil.copyfile(src / "receipt.json", folder / "receipt.json")
    with (
        gzip.open(src / "tracks.jsonl.gz", "rb") as fp,
        (folder / "tracks.jsonl").open("xb") as dst,
    ):
        shutil.copyfileobj(fp, dst)
    require(
        verify(job / "video.mp4", folder)["profile"] == OBSERVERS[sub],
        "解压观察版本不符",
    )


@contextmanager
def uncompressed(root, group, sub):
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        folder = Path(tmp)
        for job in group:
            unpack(root, job, sub, folder / job.name)
        yield folder


def one_version(root, group, sub, target, data):
    with uncompressed(root, group, sub) as pred:
        if not target.exists():
            run(group, pred, target, require_full=True)
        reports = []
        checks = []
        claims = Counter()
        for n, j in enumerate(group, 1):
            folder = target / str(n)
            r = read(folder / "report.json")
            require(r["clip"] == j.name and not r["development"], "独立报告与录像不符")
            checks.append(crosscheck(j, pred / j.name, folder, r))
            reports.append(r)
            claims.update(scores(r))
            saved(data / f"{sub}-{r['rule']}-{r['seed']}.json", r)
        audit = deliveries(target, pred)
        summary = read(target / "summary.json")
        summary.update(claims=claims, delivered=Counter())
        for a in audit:
            summary["delivered"].update(a["at_report"])
        saved(data / (sub + "-checks.json"), checks)
        saved(data / (sub + "-audit.json"), audit)
        saved(data / (sub + ".json"), summary)
        return reports


def pages(folder, name):
    for previous in (False, True):
        profiles = ("v15c" if previous else "v14", "v16")
        render(folder, profiles, previous=previous)
        page = folder / ("previous.html" if previous else "index.html")
        switch = "index.html" if previous else "previous.html"
        compare = "V14" if previous else "V15C"
        links = [f'<a href="{switch}">改与 {compare} 对照</a>']
        links.extend(
            f'<a href="../{k}/{page.name}">{title}</a>'
            for k, title in GROUPS.items()
            if k != name
        )
        html = page.read_text().replace(
            "<h1>同盘记牌对照</h1>", f"<h1>{GROUPS[name]} · 同盘记牌对照</h1>"
        )
        html = html.replace(
            '<nav id="games"',
            '<div class="links" style="flex-wrap:wrap;margin-bottom:12px">'
            + "".join(links)
            + '</div><nav id="games"',
        )
        page.write_text(html)


def score(root, out, evidence):
    seal = restore_labels(root)
    groups = jobs(root)
    check_split(groups)
    evidence.mkdir(exist_ok=True, parents=True)
    saved(evidence / "prediction-pairs.json", seal)
    for name, group in groups.items():
        data = evidence / name
        data.mkdir(exist_ok=True)
        reports = {
            v: one_version(root, group, k, out / name / k, data)
            for k, v in OBSERVERS.items()
        }
        records = []
        for n, j in enumerate(group):
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                folders = {v: Path(tmp) / k for k, v in OBSERVERS.items()}
                for k, v in OBSERVERS.items():
                    unpack(root, j, k, folders[v])
                result = evaluate(j, folders)
                for v, rows in reports.items():
                    c = result["stats"][v]
                    state = rows[n]["state"]["counts"]
                    require(
                        all(
                            c.get(k, 0) == state[k]
                            for k in (
                                "exact",
                                "checkpoints",
                                "river_exact",
                                "hand_exact",
                                "meld_exact",
                                "conflict_frames",
                            )
                        ),
                        "逐帧与原计分不一致",
                    )
                records.append(result)
        saved(data / "checks.json", records)
        saved(data / "summary.json", summarize(records))
        for prior in ("v14", "v15c"):
            saved(
                data / f"vs-{prior}.json",
                [
                    difference(a, b)
                    for a, b in zip(reports[prior], reports["v16"], strict=True)
                ],
            )
        pages(out / name, name)
        print(name, "三版复算完成", flush=True)
    guard()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--wait", action="store_true")
    cli.add_argument("--score", type=Path)
    cli.add_argument("--evidence", type=Path, default=SOURCES)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if args.check:
        require(
            verify_seal(args.root) == read(args.root / "sealed-predictions.json"),
            "封存校验失败",
        )
        print("72 份预测与原录像一致")
    elif args.score:
        score(args.root, args.score, args.evidence)
    else:
        predict_all(args.root, args.wait)
