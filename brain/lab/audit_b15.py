"""Rebuild B15 constants from training records and compare byte for byte."""

import json
import tempfile
from pathlib import Path

from train_balance import export
from train_regional import ROOT

LINEAR = [
    ("sc-pairs/models.json", "scPairs", "scPairs[3][8][320] = ", "coeff"),
    ("cs-dual/csLinear.json", "csLinear", "csLinear[3][8][256] = ", "weights"),
    ("focus/corrections.json", "scCorrection", "correction[3][8][208]=", "parameters"),
]


def audit(root):
    names = set()
    for path in sorted(root.rglob("*.json")):
        model = json.loads(path.read_text())
        if (
            not isinstance(model, dict)
            or "layers" not in model
            or "weights" not in model
        ):
            continue
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / (path.stem + ".inc")
            export(path.stem, model, p)
            if p.read_bytes() != (ROOT / "src" / p.name).read_bytes():
                raise ValueError(path)
        names.add(path.stem)
        print(path.stem, model["layers"], model.get("train_rows", model.get("train")))
    expected = set()
    if '#include "csSupply.inc"' in (ROOT / "src/b14.cpp").read_text():
        expected.add("csSupply")
    for p in (ROOT / "src").glob("b15*"):
        if p.suffix in (".hpp", ".cpp"):
            import re

            for match in re.findall(r'#include "([A-Za-z0-9]+)\.inc"', p.read_text()):
                expected.add(match)
    for sub, name, decl in [
        ("trade", "scTrade", "tradeWeights[3][32]="),
        ("cstrade", "csTrade", "csTradeWeights[3][48]="),
    ]:
        data = json.loads((root / sub / "trade.json").read_text())
        lines = ["constexpr float " + decl + "{"]
        for index in data["selected"]:
            lines.append(
                "{" + ",".join(f"{z:.8e}f" for z in data["styles"][index]) + "},"
            )
        lines.append("};")
        if ("\n".join(lines) + "\n").encode() != (
            ROOT / "src" / (name + ".inc")
        ).read_bytes():
            raise ValueError(name)
        names.add(name)
    extra = (
        [("roll/roll.json", "csRoll", "csRoll[3][8][160] = ", "weights")]
        if "csRoll" in expected
        else []
    )
    if "csAccept" in expected:
        extra.append(
            ("accept/csAccept.json", "csAccept", "csAccept[6][8][256] = ", "weights")
        )
    if "csLiveWait" in expected:
        extra.append(
            (
                "live-wait/csLiveWait.json",
                "csLiveWait",
                "csLiveWait[6][8][256] = ",
                "weights",
            )
        )
    if "scAccept" in expected:
        extra.append(
            ("sc-accept/scAccept.json", "scAccept", "scAccept[6][8][256] = ", "weights")
        )
    if "csTargetChoice" in expected:
        extra.append(
            (
                "target-choice/csTargetChoice.json",
                "csTargetChoice",
                "csTargetChoice[6][8][256] = ",
                "weights",
            )
        )
    if "csClaimValue" in expected:
        extra.append(
            (
                "claim-value/csClaimValue.json",
                "csClaimValue",
                "csClaimValue[6][8][256] = ",
                "weights",
            )
        )
    if "csCommit" in expected:
        extra.append(
            ("commit/csCommit.json", "csCommit", "csCommit[6][8][256] = ", "weights")
        )
    if "csPost" in expected:
        extra.append(("post/csPost.json", "csPost", "csPost[6][8][256] = ", "weights"))
    if "csPosition" in expected:
        extra.append(
            (
                "position-effects/csPosition.json",
                "csPosition",
                "csPosition[2][8][256] = ",
                "weights",
            )
        )
    if "csPrewait" in expected:
        extra.append(
            (
                "prewait/csPrewait.json",
                "csPrewait",
                "csPrewait[1][8][256] = ",
                "weights",
            )
        )
    if "csHighClaim" in expected:
        extra.append(
            ("claim-reward/csHighClaim.json", "csHighClaim", "csHighClaim[1][10][12] = ", "weights")
        )
    if "csReplicas" in expected:
        extra.append(
            ("replicas/csReplicas.json", "csReplicas", "csReplicas[1][8][270] = ", "weights")
        )
    if "csSwitching" in expected:
        extra.append(
            ("switching/csSwitching.json", "csSwitching", "csSwitching[1][9][513] = ", "weights")
        )
    if "csSuitChoice" in expected:
        extra.append(
            ("suit-choice/model.json", "csSuitChoice", "csSuitChoice[2][12][289] = ", "weights")
        )
    if "csContinueWin" in expected:
        extra.append(
            (
                "continue-win/csContinueWin.json",
                "csContinueWin",
                "csContinueWin[2][9][289] = ",
                "weights",
            )
        )
    if "csRetain" in expected:
        extra.append(
            (
                "retreat-compare/csRetain.json",
                "csRetain",
                "csRetain[2][8][256] = ",
                "weights",
            )
        )
    if "csPaths" in expected:
        extra.append(
            ("paths/csPaths.json", "csPaths", "csPaths[6][8][256] = ", "weights")
        )
    if "csDuel" in expected:
        extra.append(("duel/csDuel.json", "csDuel", "csDuel[6][8][256] = ", "weights"))
    if "csControl" in expected:
        extra.append(
            ("control/control.json", "csControl", "csControl[6][8][256] = ", "weights")
        )
    if "csTemporal" in expected:
        extra.append(
            (
                "temporal/temporal.json",
                "csTemporal",
                "csTemporal[6][8][256] = ",
                "weights",
            )
        )
    if "csExperts" in expected:
        extra.append(
            ("experts/experts.json", "csExperts", "csExperts[3][8][256] = ", "weights")
        )
    if "csResponses" in expected:
        extra.append(
            (
                "responses/csResponses.json",
                "csResponses",
                "csResponses[6][2][64] = ",
                "weights",
            )
        )
    if "scDecisions" in expected:
        extra.append(
            (
                "decisions/scDecisions.json",
                "scDecisions",
                "scDecisions[6][3][256] = ",
                "weights",
            )
        )
    if "scPolicy" in expected:
        extra.append(
            ("policy/policy.json", "scPolicy", "scPolicy[3][8][256] = ", "weights")
        )
    for relative, name, decl, key in LINEAR + extra:
        models = json.loads((root / relative).read_text())["models"]
        lines = ["constexpr float " + decl + "{"]
        for model in models:
            lines.append("{")
            for row in model[key]:
                lines.append("{" + ",".join(f"{z:.8e}f" for z in row) + "},")
            lines.append("},")
        lines.append("};")
        if ("\n".join(lines) + "\n").encode() != (
            ROOT / "src" / (name + ".inc")
        ).read_bytes():
            raise ValueError(name)
        names.add(name)
    choices = [("csPreference", 160, "preference"), ("scPreference", 256, "preference")]
    if "scFrontier" in expected:
        choices.append(("scFrontier", 256, "frontier"))
    if "csWaits" in expected:
        choices.append(("csWaits", 128, "waits"))
    if "scOpeningChoice" in expected:
        choices.append(("scOpeningChoice", 256, "opening-choice"))
    if "scDeclare" in expected:
        choices.append(("scDeclare", 256, "declaration"))
    if "scSafer" in expected:
        choices.append(("scSafer", 256, "safety"))
    if "csSelective" in expected:
        choices.append(("csSelective", 256, "selective"))
    if "csPursuit" in expected:
        choices.append(("csPursuit", 256, "pursuit"))
    if "scClosing" in expected:
        choices.append(("scClosing", 256, "closing"))
    if "scContext" in expected:
        choices.append(("scContext", 256, "context"))
    if "csBenefit" in expected:
        choices.append(("csBenefit", 256, "benefit"))
    for t in ["scPlain", "scAdjusted"]:
        if t in expected:
            choices.append((t, 256, "chance"))
    if "scSecond" in expected:
        choices.append(("scSecond", 256, "continued"))
    if "scLimits" in expected:
        choices.append(("scLimits", 256, "limits"))
    for name, dim, sub in choices:
        data = json.loads((root / sub / (name + ".json")).read_text())
        lines = [f"constexpr float {name}[6][{dim}] = {{"]
        for model in data["models"]:
            lines.append("{" + ",".join(f"{x:.8e}f" for x in model["weights"]) + "},")
        lines.append("};")
        if ("\n".join(lines) + "\n").encode() != (
            ROOT / "src" / (name + ".inc")
        ).read_bytes():
            raise ValueError(name)
        names.add(name)
    if "csTable" in expected:
        model = json.loads((root / "joint-table/csTable.json").read_text())
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d) / "csTable.inc"
            export("csTable", {"weights": model["parameters"]}, tmp)
            if tmp.read_bytes() != (ROOT / "src/csTable.inc").read_bytes():
                raise ValueError("csTable")
        names.add("csTable")
    if "csStructure" in expected:
        w = json.loads((root / "structure/csStructure.json").read_text())[
            "coefficients"
        ]
        line = (
            "constexpr float csStructure[96] = {"
            + ",".join(f"{q:.8e}f" for q in w)
            + "};\n"
        )
        if len(w) != 96 or (ROOT / "src/csStructure.inc").read_text() != line:
            raise ValueError("csStructure")
        names.add("csStructure")
    if expected != names:
        raise ValueError((expected - names, names - expected))
    print("All", len(names), "exports agree with training records")


if __name__ == "__main__":
    audit(ROOT / "evidence/b15")
