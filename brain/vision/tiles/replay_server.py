"""Launch the desktop V18 viewer with room for the browser's startup burst."""

import argparse

from web import Viewer, serve

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8779)
    args = parser.parse_args()
    # Chrome requests two stylesheets and four scripts in parallel. The
    # default five pending connections can drop an asset on macOS.
    Viewer.request_queue_size = 32
    serve(args.port, None, None, "v18")
