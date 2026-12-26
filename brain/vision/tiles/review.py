"""Standalone report. Relative video URLs work without a server or connection."""

import json
from pathlib import Path


def render(root, reports, summary):
    docs = []
    for i, r in enumerate(reports, 1):
        with (root / str(i) / "cases.jsonl").open() as fp:
            cases = sorted((json.loads(line) for line in fp), key=lambda a: a["frame"])
        docs.append(
            {
                "rule": r["rule"],
                "format": r["format"],
                "frames": r["frames"],
                "seed": r["seed"],
                "vision": r["vision"]["counts"],
                "state": r["state"]["counts"],
                "discards": r["discards"]["counts"],
                "cases": cases,
            }
        )
    data = json.dumps(
        {"games": docs, "summary": summary},
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).replace("<", "\\u003c")
    base = Path(__file__).parent / "review"
    page = (base / "index.html").read_text()
    page = page.replace(
        '<link rel="stylesheet" href="review.css" />',
        "<style>" + (base / "review.css").read_text() + "</style>",
    )
    page = page.replace(
        '<script src="review.js"></script>',
        "<script>" + (base / "review.js").read_text() + "</script>",
    )
    if (
        "DATA_JSON" not in page
        or 'src="review.js"' in page
        or 'href="review.css"' in page
    ):
        raise ValueError("回看页模板不完整")
    (root / "index.html").write_text(page.replace("DATA_JSON", data))
