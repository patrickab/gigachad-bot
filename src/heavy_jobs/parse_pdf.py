"""Parse one PDF with MinerU: takes the arguments of `mineru-kit parse`.

Runs in this folder's own environment, which holds none of the app's modules.
"""

import os
import sys

from mineru.kit.main import main


def parse_pdf() -> None:
    sys.argv.insert(1, "parse")
    try:
        main()
    except SystemExit as end:
        sys.stdout.flush()
        sys.stderr.flush()
        # Skips the C exit handlers: the graphics driver may still compile shaders and crashes on the memory they free.
        os._exit(end.code or 0)


if __name__ == "__main__":
    parse_pdf()
