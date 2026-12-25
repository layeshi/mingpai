"""Accounting-only changes in observed win composition at fixed payment rates."""

from income import Path, check, save


def sensitivity(doc):
    rates = {k: a["means"][0] for k, a in doc["rates"].items()}
    money = {k: a["means"][0] for k, a in doc["score"].items()}
    categories = ["small_ron", "small_self", "big_ron", "big_self"]
    payouts = {k: money[k] / rates[k] for k in categories}
    net = doc["rates"]["net"]["means"][0]
    b14 = doc["rates"]["net"]["means"][2]
    high = rates["big_ron"] + rates["big_self"]
    share = rates["big_self"] / high
    ron = payouts["big_ron"] - payouts["small_ron"]
    selfdraw = payouts["big_self"] - payouts["small_self"]
    slope = (1 - share) * ron + share * selfdraw
    gap = max(1.3292, b14 * 1.15) - net
    out = {
        "development_only": True,
        "estimate_only": True,
        "unit": "per game",
        "income_per_win": payouts,
        "net": net,
        "B14": b14,
        "high": high,
        "share": share,
        "slope": slope,
        "gap": gap,
        "required_rate_fixed_share": high + gap / slope,
        "required_self_share_of_upgrades_at_ten": (gap / (0.10 - high) - ron)
        / (selfdraw - ron),
        "examples": [],
    }
    for rate in [0.094, 0.095, 0.10, high + gap / slope]:
        delta = rate - high
        assert (
            0 < delta * share < rates["small_self"]
            and 0 < delta * (1 - share) < rates["small_ron"]
        )
        score = net + slope * delta
        out["examples"].append({"high": rate, "net": score, "gain": score / b14 - 1})
    return out


if __name__ == "__main__":
    root = Path("brain/evidence/b15")
    doc = check(root, "fixed-794-ten.json")
    doc["sensitivity"] = sensitivity(doc)
    save(root / "fixed-794-income-ten.json", doc)
    for k in ["ron", "self", "big_ron", "big_self", "dealt", "paid_self", "opening"]:
        print(k, doc["score"][k]["vs14"])
    print(doc["sensitivity"])
