"""Tells how many test files of a running `factory/gates.sh` are done.

Every second it reads what the test runners printed so far and overwrites the file the agent factory named in
`FACTORY_PROGRESS` with `<done>/<total> test files` (contract gate-progress, packages/agent-factory/src/task/gate-progress.ts).

- Consumes: the runners' output files `tmp.tests-*` in the run's folder (vitest and bun print a line per finished file),
  the python step's log (pytest prints only a share), and the number of selected files per suite
- `gates.sh` starts it beside the steps and kills it after them. A file is counted when it is first seen, so an output
  that is removed or rewritten by a rerun takes nothing back
"""

from pathlib import Path
import re
import sys
import time

# ` ✓ features/a.test.tsx (3 tests) 5ms` of vitest, `src/a.test.ts:` of bun
FINISHED_FILE = re.compile(r"^(?: *[\u2713\u276f\u00d7\u2717] +(\S+\.test\.\w+) \(\d+ tests?\b|(\S+\.test\.\w+):$)", re.MULTILINE)
ANSI_COLOR = re.compile(r"\x1b\[[\d;]*m")
PYTEST_SHARE = re.compile(r"\[ {0,2}(\d{1,3})%\]")
POLL_SECONDS = 1


def finished_files(output: str) -> set[str]:
    """The test files that vitest or bun reported in `output`."""
    return {vitest or bun for vitest, bun in FINISHED_FILE.findall(ANSI_COLOR.sub("", output))}


def pytest_share(output: str) -> float:
    """The largest share of its tests pytest reported, from 0 to 1: a rerun of failed tests starts over."""
    return max((int(percent) for percent in PYTEST_SHARE.findall(output)), default=0) / 100


def read(path: Path) -> str:
    """The file's text, empty once a runner removed it."""
    try:
        return path.read_text(errors="replace")
    except OSError:
        return ""


def main() -> None:
    progress, run_folder, python_log = map(Path, sys.argv[1:4])
    python_total, other_total = map(int, sys.argv[4:6])
    total = python_total + other_total
    if total == 0:
        return
    seen: set[tuple[str, str]] = set()
    while True:
        for output in run_folder.glob("tmp.tests-*"):
            # The suite's name tells apart files of the same path in two packages
            suite = output.name.rpartition(".")[0]
            seen |= {(suite, file) for file in finished_files(read(output))}
        python_done = round(python_total * pytest_share(read(python_log)))
        progress.write_text(f"{python_done + min(len(seen), other_total)}/{total} test files\n")
        time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    main()
