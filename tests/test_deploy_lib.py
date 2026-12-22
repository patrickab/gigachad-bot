"""deploy/lib.sh's process helpers against real processes."""

from pathlib import Path
import subprocess

import pytest

from tests.shell import REPOSITORY


def _gone(pid: int) -> bool:
    stat = Path(f"/proc/{pid}/stat")
    try:
        return stat.read_text().rsplit(")", 1)[1].split()[0] == "Z"
    except FileNotFoundError:
        return True


def test_stop_tree_kills_a_tree_ignoring_term_within_one_grace_period():
    script = f"""
source {REPOSITORY / "deploy/lib.sh"}
bash -c 'trap "" TERM; sleep 60 & wait' >/dev/null 2>&1 &
parent=$!
until child=$(pgrep -P "$parent"); do sleep 0.05; done
echo "$parent $child"
start=$EPOCHREALTIME
stop_tree 2 "$parent"
echo "$start $EPOCHREALTIME"
"""
    done = subprocess.run(["bash", "-c", script], text=True, capture_output=True, timeout=30, check=True)
    pids, times = done.stdout.splitlines()
    parent, child = map(int, pids.split())
    start, end = map(float, times.split())

    assert 1.5 < end - start < 3.5
    assert _gone(parent) and _gone(child)
    assert str(child) in done.stderr


AREA_CASES = [
    ("gigachad", ["src/frontend/app/page.tsx"], []),
    ("gigachad", [".docs/x.md"], []),
    ("gigachad", ["src/frontend/packages/chat-ui/src/palette.css"], ["learn"]),
    ("gigachad", ["packages/memory-store/ts/index.ts", "bun.lock"], ["pi-host"]),
    ("gigachad", ["learnharness-overlay/a"], ["learn"]),
    ("gigachad", ["pi-host/src/server.ts"], ["pi-host"]),
    ("gigachad", ["packages/agent-factory/src/cli.ts"], ["factory"]),
    ("gigachad", ["src/backend/server.py"], ["backend"]),
    ("gigachad", ["uv.lock"], ["backend"]),
    ("gigachad", ["pi-extensions/x.ts"], ["backend"]),
    ("gigachad", ["pi-host/a.ts", "src/frontend/b.tsx", "src/lib/c.py", "pi-host/d.ts"], ["backend", "pi-host"]),
    ("gigachad", [], []),
]


@pytest.mark.parametrize(("kind", "paths", "areas"), AREA_CASES)
def test_deploy_areas_maps_changed_paths_to_areas(kind: str, paths: list[str], areas: list[str]):
    done = subprocess.run(
        ["bash", "-c", f'source {REPOSITORY / "deploy/lib.sh"}; deploy_areas {kind}'],
        input="".join(f"{path}\n" for path in paths),
        text=True,
        capture_output=True,
        check=True,
    )

    assert done.stdout.splitlines() == areas


def test_deploy_areas_refuses_an_unknown_kind():
    done = subprocess.run(
        ["bash", "-c", f'source {REPOSITORY / "deploy/lib.sh"}; deploy_areas other'],
        input="x\n",
        text=True,
        capture_output=True,
        check=False,
    )

    assert done.returncode == 2
