"""Prepares a built UI for transfer: `compress_ui.py <build> [<former build>]`, run by `redeploy.sh` before it switches.

- Writes `<file>.br` and `<file>.gz` beside each compressible file, `src/backend/ui.py` serves them
- A file unchanged since the former build keeps its time and compressed copies: its ETag stays, so browsers get a 304
  instead of the file again
"""

from concurrent.futures import ThreadPoolExecutor
import filecmp
import gzip
import os
from pathlib import Path
import shutil
import sys

import brotli

_COMPRESSIBLE = {".css", ".eot", ".html", ".js", ".json", ".mjs", ".svg", ".ttf", ".txt", ".wasm", ".webmanifest"}
_MIN_BYTES = 1024
_ENCODERS = {
    ".br": lambda body: brotli.compress(body, quality=11),
    ".gz": lambda body: gzip.compress(body, 9, mtime=0),
}


def _prepare(file: Path, former: Path | None) -> None:
    is_unchanged = former is not None and former.is_file() and filecmp.cmp(file, former, shallow=False)
    if is_unchanged:
        shutil.copystat(former, file)
    if file.suffix not in _COMPRESSIBLE or file.stat().st_size < _MIN_BYTES:
        return
    for suffix, encode in _ENCODERS.items():
        copy = Path(f"{file}{suffix}")
        former_copy = Path(f"{former}{suffix}")
        if is_unchanged and former_copy.is_file():
            shutil.copy2(former_copy, copy)
            continue
        copy.write_bytes(encode(file.read_bytes()))
        shutil.copystat(file, copy)


def main(build: Path, former: Path | None) -> None:
    files = [path for path in build.rglob("*") if path.is_file() and path.suffix not in _ENCODERS]
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        # `list` raises what a thread raised
        list(pool.map(lambda file: _prepare(file, former and former / file.relative_to(build)), files))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else None)
