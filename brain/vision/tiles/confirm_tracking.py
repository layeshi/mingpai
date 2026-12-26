"""Second, predeclared clip panel. Same action selection, four unused test walls."""

import sys
from pathlib import Path

from make_tracking_clips import main

if __name__ == "__main__":
    main(Path(sys.argv[1]), [60802, 60813, 60820, 60825])
