"""Apply the same wall-paired payment accounting to both defense preferences."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compound.payoffs import report
from replicas.screen import designs

if __name__ == "__main__":
    assert sys.argv[1:] in ([], ["--large"])
    report(Path("brain/evidence/b15"), bool(sys.argv[1:]), "replicas", designs)
