"""Estimate paired changes with separate observations for splits and leaves."""

import numpy as np

COUNT = 64
MIN_SPLIT = 128
MIN_LEAF = 50


def partition(x, target, rows, leaf_rows, rng):
    # Only split-sample labels are used. Leaf-sample features guard against
    # extrapolating into unoccupied parts of the player observation space.
    if len(rows) < 2 * MIN_SPLIT or len(leaf_rows) < 2 * MIN_LEAF:
        return None
    cols = rng.choice(x.shape[1], size=24, replace=False)
    y = target[rows]
    total = y.sum(0)
    n = len(rows)
    best = None
    best_gain = 0.0
    for col in cols:
        u = x[rows, col]
        order = np.argsort(u)
        cut = np.flatnonzero(np.diff(u[order]) > 0) + 1
        cut = cut[(cut >= MIN_SPLIT) & (cut <= n - MIN_SPLIT)]
        if not len(cut):
            continue
        # Use an observed float as an inclusive threshold. This gives
        # exactly the same partition when exported to C++.
        values = u[order[cut - 1]]
        prefix = np.cumsum(y[order], axis=0)[cut - 1]
        diff = prefix - total * cut[:, None] / n
        gain = np.sum(diff**2, axis=1) * n / (cut * (n - cut))
        for _ in range(3):
            i = gain.argmax()
            if gain[i] <= best_gain:
                break
            threshold = values[i]
            p = np.count_nonzero(x[leaf_rows, col] <= threshold)
            if MIN_LEAF <= p <= len(leaf_rows) - MIN_LEAF:
                best_gain = gain[i]
                best = (int(col), float(threshold))
                break
            gain[i] = -1
    return best


def fit_tree(x, y, controls, pref, rng):
    split, leaves = np.array_split(rng.permutation(len(y)), 2)
    c = controls[split]
    coef = np.linalg.solve(c.T @ c + 0.5 * np.eye(c.shape[1]), -c.T @ y[split])
    adjusted = y + controls @ coef
    target = adjusted @ pref.T
    nodes = []

    def add(a, b, depth):
        node = len(nodes)
        nodes.append(None)
        branch = partition(x, target, a, b, rng) if depth < 4 else None
        if branch is None:
            nodes[node] = {
                "value": adjusted[b].mean(0).tolist(),
                "split_n": len(a),
                "leaf_n": len(b),
            }
        else:
            k, t = branch
            lo = x[a, k] <= t
            check = x[b, k] <= t
            left = add(a[lo], b[check], depth + 1)
            right = add(a[~lo], b[~check], depth + 1)
            nodes[node] = {"feature": k, "threshold": t, "left": left, "right": right}
        return node

    add(split, leaves, 0)
    assert sum(n.get("leaf_n", 0) for n in nodes) == len(leaves)
    assert sum(n.get("split_n", 0) for n in nodes) == len(split)
    return nodes


def estimate(x, trees):
    size = len(trees[0][-1]["value"])
    result = np.zeros((len(x), size))
    for tree in trees:
        pending = [(0, np.arange(len(x)))]
        while pending:
            j, ix = pending.pop()
            if not len(ix):
                continue
            node = tree[j]
            if "value" in node:
                result[ix] += node["value"]
            else:
                lo = x[ix, node["feature"]] <= node["threshold"]
                pending.append((node["left"], ix[lo]))
                pending.append((node["right"], ix[~lo]))
    return result / len(trees)


def forest(x, y, c, pref, seed, check, count=COUNT):
    rng = np.random.default_rng(seed)
    trees = []
    for j in range(count):
        check()
        trees.append(fit_tree(x, y, c, pref, rng))
    return trees
