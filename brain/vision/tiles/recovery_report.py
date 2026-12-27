"""Paired evaluations. Verify and seal all 24 x 3 predictions before opening any answers."""

import argparse
import gzip
import hashlib
import json
import shutil
import tempfile
import time
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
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
SOURCES = ROOT / "brain/evidence/vision-recovery"


@dataclass(frozen=True)
class Study:
    sources: Path
    previous: str
    current: str
    earlier_walls: int

    @property
    def observers(self):
        return {"baseline": "v14", "previous": self.previous, "current": self.current}


RECOVERY = Study(SOURCES, "v15c", "v16", 155)
OBSERVERS = RECOVERY.observers
VERIFY = Study(ROOT / "brain/evidence/vision-verify", "v16", "v17", 179)


def guard(study=RECOVERY):
    for line in (study.sources / "frozen.sha256").read_text().splitlines():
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


def predict_one(root, j, sub, version, study=RECOVERY):
    folder = root / "sealed" / sub / j.name
    video = j / "video.mp4"
    if folder.exists():
        return checked(video, folder, version)
    guard(study)
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        work = Path(tmp)
        pred = work / "raw"
        predict(video, pred, version)
        receipt = verify(video, pred)
        guard(study)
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


def verify_seal(root, study=RECOVERY):
    guard(study)
    all_rows = {}
    videos = set()
    outputs = {v: set() for v in study.observers.values()}
    for name, group in jobs(root).items():
        all_rows[name] = []
        for j in group:
            rec = {}
            for sub, version in study.observers.items():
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


def predict_all(root, wait=False, study=RECOVERY):
    guard(study)
    queue = [j for group in jobs(root).values() for j in group]
    while queue:
        for j in queue:
            if not (j / "video.mp4").is_file():
                continue
            for sub, v in study.observers.items():
                predict_one(root, j, sub, v, study)
            queue.remove(j)
            break
        else:
            require(wait, "尚有录像未生成")
            time.sleep(15)
    seal = verify_seal(root, study)
    dest = root / "sealed-predictions.json"
    if dest.exists():
        require(read(dest) == seal, "已有不同的封存清单")
    else:
        with dest.open("x") as fp:
            json.dump(seal, fp, indent=2)
    print(time.ctime(), "三组共 72 份预测全部通过校验", flush=True)


def check_split(groups, study=RECOVERY):
    selected = read(study.sources / "splits.json")
    require(
        not selected["overlap"] and selected["prior"] == study.earlier_walls,
        "历史去重记录不完整",
    )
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


def restore_labels(root, study=RECOVERY):
    """Only restore byte-identical render files once all receipts have passed."""
    seal = verify_seal(root, study)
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


def restore_scored_job(job, study):
    """Reopen one published clip without running an earlier frozen scorer."""
    group = job.parent.name
    require(group in GROUPS, "未知批次")
    root = job.parent.parent
    seal = read(root / "sealed-predictions.json")
    require(
        seal == read(study.sources / "prediction-pairs.json"), "已公布的封存清单不符"
    )
    row = next(r for r in seal[group] if r["clip"] == job.name)
    video = job / "video.mp4"
    require(digest(video) == row["input"], "录像校验失败")
    for sub, profile in study.observers.items():
        r = checked(video, root / "sealed" / sub / job.name, profile)
        require(r["output"] == row[profile], "已公布的预测不符")
    report = ROOT / "outputs" / study.sources.name / group / "current"
    due = next(
        read(p.with_name("checksums.json"))["source"]
        for p in report.glob("*/report.json")
        if read(p)["clip"] == job.name
    )
    for name in ("settings.json", "plan.json", "events.json", "record.json"):
        require(digest(job / name) == due[name], "场景记录不符")
    with tempfile.TemporaryDirectory(dir=job) as d:
        data = Path(d) / "frames"
        with gzip.open(job / "frames.jsonl.gz", "rb") as src, data.open("xb") as dst:
            shutil.copyfileobj(src, dst)
        require(digest(data) == due["frames.jsonl"], "标注不符")
        (job / "frames.jsonl").hardlink_to(data)


def unpack(root, job, sub, folder, study=RECOVERY):
    folder.mkdir()
    src = root / "sealed" / sub / job.name
    shutil.copyfile(src / "receipt.json", folder / "receipt.json")
    with (
        gzip.open(src / "tracks.jsonl.gz", "rb") as fp,
        (folder / "tracks.jsonl").open("xb") as dst,
    ):
        shutil.copyfileobj(fp, dst)
    require(
        verify(job / "video.mp4", folder)["profile"] == study.observers[sub],
        "解压观察版本不符",
    )


@contextmanager
def uncompressed(root, group, sub, study=RECOVERY):
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        folder = Path(tmp)
        for job in group:
            unpack(root, job, sub, folder / job.name, study)
        yield folder


def one_version(root, group, sub, target, data, study=RECOVERY):
    with uncompressed(root, group, sub, study) as pred:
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


def pages(folder, name, study=RECOVERY):
    for previous in (False, True):
        profiles = (study.previous if previous else "v14", study.current)
        render(folder, profiles, previous=previous)
        page = folder / ("previous.html" if previous else "index.html")
        switch = "index.html" if previous else "previous.html"
        compare = "V14" if previous else study.previous.upper()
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


def score(root, out, evidence, study=RECOVERY):
    seal = restore_labels(root, study)
    groups = jobs(root)
    check_split(groups, study)
    evidence.mkdir(exist_ok=True, parents=True)
    saved(evidence / "prediction-pairs.json", seal)
    for name, group in groups.items():
        data = evidence / name
        data.mkdir(exist_ok=True)
        reports = {
            v: one_version(root, group, k, out / name / k, data, study)
            for k, v in study.observers.items()
        }
        records = []
        for n, j in enumerate(group):
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                folders = {v: Path(tmp) / k for k, v in study.observers.items()}
                for k, v in study.observers.items():
                    unpack(root, j, k, folders[v], study)
                result = evaluate(j, folders, current=study.current)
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
        for prior in ("v14", study.previous):
            saved(
                data / f"vs-{prior}.json",
                [
                    difference(a, b)
                    for a, b in zip(reports[prior], reports[study.current], strict=True)
                ],
            )
        pages(out / name, name, study)
        print(name, "三版复算完成", flush=True)
    guard(study)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--v17", action="store_true")
    cli.add_argument("--wait", action="store_true")
    cli.add_argument("--score", type=Path)
    cli.add_argument("--evidence", type=Path)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    study = VERIFY if args.v17 else RECOVERY
    if args.check:
        require(
            verify_seal(args.root, study)
            == read(args.root / "sealed-predictions.json"),
            "封存校验失败",
        )
        print("72 份预测与原录像一致")
    elif args.score:
        score(args.root, args.score, args.evidence or study.sources, study)
    else:
        predict_all(args.root, args.wait, study)
