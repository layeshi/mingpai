"""Exercise local budget, resume and failure paths without authorizing any real job."""

import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lab"))
from pilot import budget, read, save


def fails(exception, fn):
    try:
        fn()
    except exception:
        return
    raise AssertionError(exception)


with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)

    def task(seconds=10, plan="test"):
        with budget(root, plan, seconds) as check:
            check()

    fails(ValueError, lambda: task(0))
    (root / "pause").touch()
    fails(InterruptedError, task)
    (root / "pause").unlink()
    with patch("pilot.time.monotonic", side_effect=[1, 13, 13]):
        fails(TimeoutError, task)
    fails(TimeoutError, task)
    fails(ValueError, lambda: task(11))
    root = root / "new"
    task()
    fails(ValueError, lambda: task(plan="changed"))
    path = root / "ledger.json"
    state = read(path)
    import time

    state["started"] = time.time() - 0.1
    save(path, state)
    task()
    assert read(path)["history"] == ["complete", "interrupted", "complete"]

    def failure():
        with budget(root, "test", 10):
            raise RuntimeError("synthetic failure")

    fails(RuntimeError, failure)
    task()
    assert read(path)["history"][-2:] == ["synthetic failure", "complete"]
