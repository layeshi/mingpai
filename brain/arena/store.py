"""Local, append-only experiment evidence. One serial worker per run."""

import json
import os
import subprocess
import time
import zlib
from hashlib import sha256
from pathlib import Path

from engine import ROOT, RULE, VERSIONS, digest, freeze, plan, play, summarize
from stats import report


def save(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, separators=(",", ":")))
    os.replace(temp, path)


def read(path):
    return json.loads(path.read_text())


def checks(binary):
    p = subprocess.run(
        [Path(binary).with_name("mingju_audit")],
        text=True,
        capture_output=True,
        check=False,
        timeout=60,
    )
    tests = ROOT / "tests"
    corpus = ROOT / "fixtures/corpus.json"
    q = subprocess.run(
        [os.sys.executable, tests / "check_corpus.py"],
        text=True,
        capture_output=True,
        check=False,
        timeout=15,
    )
    return {
        "hidden": p.returncode == 0 and "isolation=320" in p.stdout,
        "probe": p.stdout.strip(),
        "splits": q.returncode == 0,
        "corpus": sha256(corpus.read_bytes()).hexdigest(),
    }


def audit(cfg, jobs, records, attempts, proof):
    faults = []

    def fail(code, scope="all"):
        faults.append({"code": code, "scope": scope})

    if cfg["rule"] != RULE or cfg["versions"] != VERSIONS or jobs != list(plan(cfg)):
        fail("manifest")
    if not proof.get("hidden"):
        fail("hidden-information")
    if not proof.get("splits") or proof.get("corpus") != cfg.get("corpus"):
        fail("corpus")
    if cfg["threads"] != 1 or not 0 < cfg["limit"] <= 500 or cfg["game_timeout"] != 10:
        fail("budget")
    if set(cfg["held_out"]) & (set(cfg["tuned_opponents"]) | set(cfg["opponents"])):
        fail("held-out-opponent")
    if len({j["wall"] for j in jobs}) != cfg["count"]:
        fail("duplicate-wall")
    if set(records) != set(attempts) or set(attempts) - set(range(cfg["games"])):
        fail(
            "attempt-ledger",
            sorted((set(attempts) ^ set(records)) | (set(attempts) - set(range(cfg["games"])))),
        )
    expected = list(plan(cfg))
    for j in expected:
        k = j["id"]
        if j["wall"] in cfg["training_walls"]:
            fail("sample-overlap", k)
        if k >= len(jobs) or jobs[k]["seeds"] != j["seeds"] or len(set(j["seeds"])) < 4:
            fail("random-source", k)
        if k not in records:
            fail("missing", k)
            continue
        r = records[k]
        if r["status"] != "ok" or r.get("timeout") or r.get("max_us", 0) > cfg["limit"] * 1000:
            fail("timeout-or-failure", k)
        if r.get("job") != digest(j) or r.get("evidence") != attempts.get(k):
            fail("mismatch", k)
    return faults


class Run:
    def __init__(self, folder, binary, config=None, parent=None):
        self.path = Path(folder)
        self.binary = Path(binary).resolve()
        self.id = self.path.name
        manifest = self.path / "plan.json"
        if config is not None:
            self.path.mkdir(parents=True, exist_ok=False)
            cfg = freeze(self.binary, **config)
            save(
                manifest,
                {
                    "id": self.id,
                    "parent": parent,
                    "cfg": cfg,
                    "jobs": list(plan(cfg)),
                    "created": time.time(),
                },
            )
            save(self.path / "state.json", {"state": "paused", "plan": digest(read(manifest))})
        data = read(manifest)
        self.cfg, self.jobs = data["cfg"], data["jobs"]
        self.parent = data["parent"]
        self.state = read(self.path / "state.json")
        self.records = {int(p.stem): read(p) for p in self.path.glob("[0-9]*.json")}
        self.paused = False

    def update(self, status, **values):
        if self.state["state"] != status:
            with (self.path / "transitions.jsonl").open("a") as log:
                log.write(
                    json.dumps({"at": time.time(), "state": status, "recorded": len(self.records)})
                    + "\n"
                )
        self.state = dict(self.state, state=status, **values)
        save(self.path / "state.json", self.state)

    def check_plan(self):
        if (
            digest(read(self.path / "plan.json")) != self.state["plan"]
            or sha256(self.binary.read_bytes()).hexdigest() != self.cfg["binary"]
            or sha256(self.binary.with_name("mingju_audit").read_bytes()).hexdigest()
            != self.cfg.get("audit_binary")
            or self.jobs != list(plan(self.cfg))
            or self.cfg["versions"] != VERSIONS
            or self.cfg["rule"] != RULE
        ):
            raise ValueError("原清单、规则或程序版本已改变，请新建实验")

    def game(self, k):
        if type(k) != int or k not in self.records:
            raise ValueError("这盘还没有运行")
        path = self.path / f"{k}.z"
        if not path.is_file():
            raise ValueError(self.records[k].get("error", "缺少裁判记录"))
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != self.records[k]["evidence"]:
            raise ValueError("记录校验失败")
        return json.loads(zlib.decompress(raw))

    def branch(self, k, step, action):
        self.check_plan()
        frames = self.game(k)["frames"]
        job = self.jobs[k]
        if (
            type(step) != int
            or not 0 <= step < len(frames)
            or action not in frames[step]["players"][job["seat"]]["legal"]
        ):
            raise ValueError("分支动作不合法")
        return play(self.binary, self.cfg, job, (step, job["seat"], action))

    def one(self, job):
        k = job["id"]
        marker = self.path / f"{k}.attempt"
        start = time.monotonic()
        try:
            # A previous crash after reservation is evidence, never silently retry it.
            marker.touch(exist_ok=False)
            game = play(self.binary, self.cfg, job)
            summary = summarize(game)
            raw = zlib.compress(json.dumps(game, separators=(",", ":")).encode(), 3)
            (self.path / f"{k}.z").write_bytes(raw)
            summary.update(status="ok", evidence=sha256(raw).hexdigest())
            if summary["timeout"]:
                summary.update(status="timeout", error="决策超时")
        except (OSError, ValueError, KeyError, IndexError, subprocess.SubprocessError) as exc:
            timeout = isinstance(exc, subprocess.TimeoutExpired)
            error = "上次运行中断" if isinstance(exc, FileExistsError) else str(exc)
            summary = {
                "status": "timeout" if timeout else "failed",
                "error": error,
                "timeout": int(timeout),
                "elapsed": time.monotonic() - start,
                "evidence": None,
            }
        summary["job"] = digest(job)
        save(self.path / f"{k}.json", summary)
        save(marker, {"hash": digest(summary), "evidence": summary["evidence"]})
        self.records[k] = summary

    def verify(self):
        self.check_plan()
        proof = checks(self.binary)
        attempts = {}
        errors = []
        for path in self.path.glob("*.attempt"):
            k = int(path.stem)
            item = read(path) if path.stat().st_size else {}
            attempts[k] = item.get("evidence")
            if (
                k not in self.records
                or item.get("hash") != digest(self.records[k])
                or (
                    not path.with_suffix(".json").exists()
                    or read(path.with_suffix(".json")) != self.records[k]
                )
            ):
                errors.append({"code": "lost-result", "scope": k})
            elif self.records[k]["status"] == "ok":
                try:
                    game = self.game(k)
                    if (
                        game["job"] != self.jobs[k]
                        or digest(game["wall"]) != self.jobs[k]["wall"]
                        or sum(game["scores"]) != 0
                        or any(
                            self.records[k][key] != value for key, value in summarize(game).items()
                        )
                    ):
                        raise ValueError("incorrect record")
                except (OSError, ValueError, KeyError, IndexError, zlib.error):
                    errors.append({"code": "damaged-game", "scope": k})
        errors.extend(audit(self.cfg, self.jobs, self.records, attempts, proof))
        return {"experiment": self.id, "passed": not errors, "errors": errors, "proof": proof}

    def run(self, stop_after=None):
        self.check_plan()
        self.update("running")
        for j in self.jobs:
            if j["id"] in self.records:
                continue
            if self.paused or len(self.records) == stop_after:
                self.update("paused")
                return
            self.one(j)
        self.update("checking")
        evidence = self.verify()
        save(self.path / "audit.json", evidence)
        self.update("complete" if evidence["passed"] else "invalid")

    def validation(self):
        # Re-check on disk on every published read, including after restarting the server.
        saved = read(self.path / "audit.json")
        errors = []
        try:
            self.check_plan()
            if (
                not saved["passed"]
                or saved["experiment"] != self.id
                or len(self.records) != len(self.jobs)
            ):
                raise ValueError("清单或盘数不一致")
            if (
                sha256((ROOT / "fixtures/corpus.json").read_bytes()).hexdigest()
                != self.cfg["corpus"]
            ):
                raise ValueError("题库版本已变更")
            for j in self.jobs:
                k = j["id"]
                r = self.records[k]
                item = read(self.path / f"{k}.attempt")
                if (
                    r != read(self.path / f"{k}.json")
                    or digest(r) != item["hash"]
                    or r["evidence"] != item["evidence"]
                    or r["status"] != "ok"
                    or r["job"] != digest(j)
                    or sha256((self.path / f"{k}.z").read_bytes()).hexdigest() != r["evidence"]
                ):
                    errors.append({"code": "record-changed", "scope": k})
        except (OSError, ValueError, KeyError, TypeError) as e:
            errors.append({"code": "cannot-revalidate", "scope": str(e)})
        return dict(saved, passed=not errors, errors=errors)

    def details(self):
        data = report(self.cfg, self.jobs, self.records.copy())
        audit_path = self.path / "audit.json"
        status = self.state["state"]
        evidence = read(audit_path) if audit_path.exists() else None
        if status == "complete":
            evidence = self.validation() if evidence else None
            if not evidence or not evidence["passed"]:
                status = "invalid"
        return dict(
            **data,
            id=self.id,
            config=self.cfg,
            state=status,
            parent=self.parent,
            error=self.state.get("error"),
            audit=evidence,
        )
