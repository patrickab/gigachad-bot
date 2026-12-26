"""`factory/preview_findings.ts` writes its sample findings into a running preview's own memory store and nowhere else.

The preview is a state file and one sleeping process in place of its genai-host, under a state folder of the test's own.
"""

from collections.abc import Callable, Iterator
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from lib.previews import preview_runtime
from lib.previews.preview_plans import FedFolders
from lib.previews.preview_runtime import PreviewState, ProcessState
from tests.support.processes import requires_proc

SCRIPT = Path(__file__).resolve().parents[4] / "factory" / "preview_findings.ts"
PORT = 8150
URL = f"http://127.0.0.1:{PORT}/preview/{PORT}"

pytestmark = [requires_proc, pytest.mark.skipif(shutil.which("bun") is None, reason="needs bun")]


@pytest.fixture
def start_preview(tmp_path, monkeypatch) -> Iterator[Callable[[Path], Path]]:
    """Record a running preview whose genai-host reads the given memory store; answers the preview's data folder."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("PREVIEW_PYTHON", sys.executable)
    processes = []
    data_dir = preview_runtime.preview_directory("sample") / "data"

    def start(store: Path) -> Path:
        process = subprocess.Popen(["sleep", "60"], env={**os.environ, "MEMORY_STORE_ROOT": str(store)})
        processes.append(process)
        data_dir.mkdir(parents=True)
        recorded = ProcessState(
            name="genai_host", pid=process.pid, start_ticks=preview_runtime.process_stat(process.pid)[2], ready_url="", log="",
        )
        preview_runtime.write_state(PreviewState(
            task_id="sample", boot_id=preview_runtime.current_boot_id(), url=URL, started_at=0, ready_timeout_s=1,
            ports={"frontend": PORT}, database=None, data_dir=str(data_dir), processes=[recorded],
        ))
        return data_dir

    yield start
    for process in processes:
        process.kill()
        process.wait()


def feed(url: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["bun", str(SCRIPT), url], capture_output=True, text=True, timeout=60)


def added_titles(store: Path) -> list[str]:
    logs = store.glob("gigachad-bot/explorations/*/findings.jsonl")
    changes = [json.loads(line) for log in logs for line in log.read_text().splitlines()]
    return sorted(change["data"]["title"] for change in changes if change["op"] == "add")


def test_the_samples_land_in_the_previews_store_once_however_often_it_is_fed(tmp_path, start_preview):
    store = preview_runtime.preview_directory("sample") / "data" / "memory_store"
    start_preview(store)

    first = feed(URL)
    first_titles = added_titles(store)
    second = feed(URL)

    assert (first.returncode, second.returncode) == (0, 0), first.stderr + second.stderr
    assert first_titles and added_titles(store) == first_titles == sorted(set(first_titles))
    assert not (tmp_path / "home" / ".pi").exists()


def test_every_file_a_sample_names_opens_in_the_throwaway_repository(start_preview):
    data_dir = preview_runtime.preview_directory("sample") / "data"
    store = data_dir / "memory_store"
    start_preview(store)
    thread_folder = FedFolders(data_dir, store).copy_of("gigachad-bot")
    thread_folder.mkdir(parents=True)

    fed = feed(URL)

    assert fed.returncode == 0, fed.stderr
    logs = store.glob("gigachad-bot/explorations/*/findings.jsonl")
    changes = [json.loads(line) for log in logs for line in log.read_text().splitlines()]
    evidence = [entry for change in changes if change["op"] == "add" for entry in change["data"]["evidence"]]
    named = [entry for entry in evidence if "file" in entry]
    assert named
    for entry in named:
        assert len((thread_folder / entry["file"]).read_text().splitlines()) >= entry["line"], entry


@pytest.mark.parametrize("target", ["a store outside the preview", "a link out of the preview", "a URL of no running preview"])
def test_any_other_target_is_refused_and_nothing_is_written(tmp_path, start_preview, target):
    outside = tmp_path / "owners_store"
    outside.mkdir()
    inside = preview_runtime.preview_directory("sample") / "data" / "memory_store"
    is_inside_store = target != "a store outside the preview"
    start_preview(inside if is_inside_store else outside)
    if target == "a link out of the preview":
        inside.symlink_to(outside)

    result = feed("http://127.0.0.1:8199/preview/8199" if target == "a URL of no running preview" else URL)

    assert result.returncode == 1, result.stdout
    assert list(outside.iterdir()) == []
    assert not list(inside.glob("gigachad-bot"))
