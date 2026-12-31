"""Read verified reports and evaluate a single local record in memory."""

import json
import re
import sys
from hashlib import sha256
from pathlib import Path

ARCHIVE = Path(__file__).resolve().parents[1] / "evidence/external"
sys.path.append(str(ARCHIVE.parents[1] / "lab"))
ALLOWED = {"plan.json", "example.jsonl", "native.json", "walls.jsonl"}


def checked(folder):
    data = (folder / "report.json").read_bytes()
    if sha256(data).hexdigest() != (folder / "report.sha256").read_text().strip():
        raise ValueError("报告校验失败")
    report = json.loads(data)
    if (
        report["rule"] not in ("cs", "sc")
        or not report["cases"]
        or "plan.json" not in report["files"]
    ):
        raise ValueError("报告内容不完整")
    for name, expected in report["files"].items():
        path = folder / name
        if (
            name not in ALLOWED
            or path.is_symlink()
            or sha256(path.read_bytes()).hexdigest() != expected
        ):
            raise ValueError("实验文件已改变")
    if "summary" in report:
        if "walls.jsonl" not in report["files"]:
            raise ValueError("缺少逐墙成绩")
        rows = (folder / "walls.jsonl").read_text().splitlines()
        if len(rows) != report["summary"]["walls"]:
            raise ValueError("牌墙数量不符")
    return report


def catalog(local=None, selection=None):
    options = []
    for name, root in [("内置", ARCHIVE), ("本机", local)]:
        if root is None:
            continue
        for folder in sorted(root.iterdir() if root.is_dir() else []):
            if (
                folder.is_symlink()
                or not folder.is_dir()
                or not re.fullmatch(r"[\w-]+", folder.name)
            ):
                continue
            label = f"{name} · {folder.name}"
            if selection and selection != label:
                continue
            try:
                if (folder / "failed.json").is_file():
                    raise ValueError("实验失败，详见本地 failed.json")
                report = checked(folder)
                if selection:
                    return report
                options.append(
                    {
                        "name": label,
                        "rule": report["rule"],
                        "reference": report["reference"],
                        "walls": report.get("summary", {}).get("walls"),
                    }
                )
            except (ValueError, OSError, KeyError, TypeError, IndexError) as e:
                if selection:
                    raise ValueError("报告未通过校验，成绩已停用") from e
                options.append({"name": label, "error": "未完成或文件损坏，成绩已停用"})
    if selection:
        raise ValueError("未找到报告")
    return options


def import_record(binary, body):
    executable = binary if binary.name != "mingju_match" else binary.with_name("region_exam")
    if not executable.is_file():
        raise ValueError("请先构建 region_exam，再导入牌谱")
    if not isinstance(body, dict) or body.get("rule") not in ("cs", "sc"):
        raise ValueError("请选择长沙或四川的明局格式牌谱")
    record = body.get("record")
    if not isinstance(record, dict) or record.get("rule") != body["rule"]:
        raise ValueError("请检查牌谱格式和所选玩法是否一致")
    from regional_exam import review

    return {
        "rule": body["rule"],
        "reference": "record",
        "cases": [review(executable, record)],
    }
