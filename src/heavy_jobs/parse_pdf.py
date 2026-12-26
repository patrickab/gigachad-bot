"""Parse one PDF with MinerU: takes the arguments of `mineru-kit parse`.

- Runs in this folder's own environment (`pyproject.toml`): imports neither `lib`, `backend` nor `config`
- Ends without the C library's exit handlers: the graphics driver may still compile shaders in its own threads by then,
  and crashed on the memory those handlers free, after a complete parse
"""

import os
import sys

from mineru.kit.main import main


def parse_pdf() -> None:
    """Run `mineru-kit parse` with this process's arguments, ends the process."""
    sys.argv.insert(1, "parse")
    try:
        main()
    except SystemExit as end:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(end.code or 0)


if __name__ == "__main__":
    parse_pdf()
