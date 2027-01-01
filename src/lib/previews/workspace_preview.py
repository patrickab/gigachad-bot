"""Live previews of factory workspaces: the app runs in the workspace's folder itself, so edits hot-reload.

Per repository the most recently selected previews stay running, idle ones stop, and a crashed one restarts when it is
looked at. A preview keeps its ports and agent address until `forget`. The calls block on subprocesses, the database and
HTTP.
"""

import os
from pathlib import Path
import shutil
import signal
import sys
from threading import Thread
import time
from typing import Literal
from urllib.parse import urlsplit

from pydantic import BaseModel

from lib.foundation.machine_settings import MachineFileError, MachineSettingsUnavailable, machine_settings
from lib.previews.preview_runtime import (
    PREVIEW_ID,
    PreviewConfig,
    PreviewError,
    PreviewNotConfigured,
    PreviewState,
    ProcessState,
    allocate_ports,
    create_empty_database,
    current_boot_id,
    database_name,
    drop_database,
    end_processes,
    ended_error,
    ended_process,
    fill_placeholders,
    new_state,
    placeholder_values,
    preview_directory,
    preview_lock,
    preview_processes,
    preview_server_url,
    preview_status,
    read_log_tail,
    read_preview_config,
    reap_children,
    responds,
    shared_lock,
    spawn_process,
    start_processes,
    state_root,
    stop_preview,
    through_gate,
    write_state,
)
from lib.storage.database_copy import DatabaseCopyError, copy_database

KEY_PREFIX = "live-"
IDLE_SECONDS = 15 * 60
# No process of a section can have this name: a `PortName` holds no dash.
COPY_PROCESS = "database-copy"
TCP_ESTABLISHED = "01"
OPEN_WAIT_SECONDS = 180.0
OPEN_POLL_SECONDS = 0.5
SOURCE_ROOT = Path(__file__).resolve().parents[2]


class WorkspacePreview(BaseModel):
    """A workspace's preview: where the browser frames it (`url`) and where a host process reaches it (`agent_url`)."""

    state: Literal["starting", "ready", "failed", "stopped"]
    # None while stopped or failed.
    url: str | None
    # Empty while the session has no worktree.
    agent_url: str
    # Kept after an automatic restart.
    error: str | None
    # Whether the repository offers the preview as the whole window.
    app: bool


class LiveState(PreviewState):
    """What `state.json` keeps of a workspace's preview besides a task preview's fields.

    - `is_stopped`: runs nothing, stopped or never started
    - `is_failed`: its last start failed; `error` says why
    - `was_ready`: every process answered since the last start, so a process that ends now crashed
    - `is_database_copied`: `database` is a copy, which goes when the preview stops
    """

    repo: str
    worktree: str
    selected_at: float
    agent_url: str
    app: bool
    is_stopped: bool = False
    is_failed: bool = False
    was_ready: bool = False
    is_database_copied: bool = False
    error: str | None = None


def prepare(workspace_id: str, repo: Path, worktree: Path) -> WorkspacePreview | None:
    """Give the workspace its preview without starting it; one it already has is left as it is.

    None when *worktree*'s `factory.yaml` has no `preview` section.
    """
    key = _key(workspace_id)
    try:
        config = read_preview_config(worktree).live_variant()
    except PreviewNotConfigured:
        return None
    with preview_lock(key):
        if _read(key) is None:
            _new_live_state(key, config, repo, worktree)
    return status(workspace_id)


def select(workspace_id: str, repo: Path, worktree: Path) -> WorkspacePreview | None:
    """Mark the workspace the most recently selected of *repo* and start its preview in *worktree* unless it runs.

    None when *worktree*'s `factory.yaml` has no `preview` section.
    """
    key = _key(workspace_id)
    try:
        config = read_preview_config(worktree).live_variant()
    except PreviewNotConfigured:
        return None
    try:
        warm_previews = machine_settings().warm_previews
    except (MachineFileError, MachineSettingsUnavailable) as exc:
        raise PreviewError(str(exc)) from exc
    with preview_lock(key):
        reap_children()
        state = _read(key) or _new_live_state(key, config, repo, worktree)
        state.selected_at = time.time()
        if _needs_start(state):
            _start(state, crash=_crash_error(state))
        else:
            write_state(state)
    try:
        started = _checked_state(key)
        return None if started is None else _preview_of(started)
    finally:  # after the answer: stopping others takes long enough for this one to be up
        _make_room_for(state, warm_previews)


def open_for_agent(workspace_id: str, repo: Path, worktree: Path, url: str) -> str | None:
    """Start the workspace's preview when *url* is its address, and wait until it answers; why it does not, else None."""
    state = _read(_key(workspace_id))
    if state is None or _address(url) != _address(state.agent_url):
        return None
    try:
        if select(workspace_id, repo, worktree) is None:
            return None
        deadline = time.monotonic() + OPEN_WAIT_SECONDS
        while (preview := status(workspace_id, is_probed=True)) is not None and preview.state == "starting":
            if time.monotonic() > deadline:
                return f"it is still starting after {OPEN_WAIT_SECONDS:.0f} s, open it again"
            time.sleep(OPEN_POLL_SECONDS)
    except PreviewError as exc:
        return str(exc)
    if preview is None or preview.state == "ready":
        return None
    return preview.error or "it was stopped"


def offered(repo: Path) -> WorkspacePreview | None:
    """What a session without a worktree can start again, by *repo*'s own `factory.yaml`; None when that has no preview."""
    try:
        is_app = read_preview_config(repo).app
    except PreviewNotConfigured:
        return None
    except PreviewError:  # the start reads the section again and tells what is wrong
        is_app = False
    return WorkspacePreview(state="stopped", url=None, agent_url="", error=None, app=is_app)


def _address(url: str) -> tuple[str | None, int | None]:
    try:
        parts = urlsplit(url)
        return "127.0.0.1" if parts.hostname == "localhost" else parts.hostname, parts.port
    except ValueError:  # no valid port
        return None, None


def keep(workspace_id: str) -> WorkspacePreview | None:
    """Count a running preview as used now, which starts nothing; its status."""
    key = _key(workspace_id)
    with preview_lock(key):
        state = _read(key)
        if state is not None and not (state.is_stopped or state.is_failed):
            state.selected_at = time.time()
            write_state(state)
    return status(workspace_id)


def stop(workspace_id: str) -> WorkspacePreview | None:
    """Stop the workspace's preview until it is selected again, unless an agent's browser has it open; its status."""
    key = _key(workspace_id)
    with preview_lock(key):
        reap_children()
        state = _read(key)
        # The agent's browser gets in only once the preview is ready: before, a connection is the readiness probe's
        is_spared = state is not None and state.was_ready and _is_open_in_agent_browser(state)
        if state is not None and not state.is_stopped and not is_spared:
            state.is_failed = False
            state.error = None
            _stop(state)
    return status(workspace_id)


def status(workspace_id: str, is_probed: bool = False) -> WorkspacePreview | None:
    """The workspace's preview, restarted if it crashed; None when it was never prepared or selected, or was forgotten.

    *is_probed* asks a preview that was ready once over HTTP again, instead of trusting its live processes.
    """
    state = _checked_state(_key(workspace_id))
    if state is None:
        return None
    try:
        return _preview_of(state, is_probed)
    except PreviewError as exc:  # no gate address: it must not fail the requests that only show the preview
        return _answer(state, "failed", url=None, error=str(exc))


def _checked_state(key: str) -> LiveState | None:
    """The preview's state, a crashed one restarted and one that lost a process during its copy failed."""
    reap_children()
    state = _read(key)
    if state is not None and _crash_error(state) is not None:
        state = _restarted_after_crash(key)
    if state is not None and _copying_error(state) is not None:
        state = _failed_during_copy(key)
    return state


def _preview_of(state: LiveState, is_probed: bool = False) -> WorkspacePreview:
    """What *state* reads as now. `PreviewError` when it needs the preview gate's address and there is none."""
    if state.is_stopped:
        return _answer(state, "stopped", url=None)
    if state.is_failed:
        return _answer(state, "failed", url=None)
    if _copy_process(state) is not None:
        return _answer(state, "starting", url=through_gate(state.url))
    # `_checked_state` has restarted a ready preview that lost a process.
    if state.was_ready and not is_probed:
        return _answer(state, "ready", url=through_gate(state.url))
    preview = preview_status(state)
    if preview.state == "ready" and not state.was_ready:
        _mark_ready(state.task_id, state.started_at)
    if preview.state == "failed" and state.was_ready:
        # Its processes run but do not all answer: one is reloading an edit.
        return _answer(state, "starting", url=through_gate(state.url))
    return _answer(state, preview.state, url=preview.url, error=preview.error)


def stop_idle() -> int:
    """Stop the running previews that are out of use (module docstring); the number stopped."""
    selected_before = time.time() - IDLE_SECONDS
    idle = [
        state for state in _live_states()
        if not state.is_stopped and state.selected_at < selected_before and not _is_open_in_agent_browser(state)
    ]
    return sum(_stop_unless_used_since(state) for state in idle)


def _is_open_in_agent_browser(state: LiveState) -> bool:
    """Whether a page of the preview is open through its own gate, which only host processes reach."""
    if state.review_url is None:
        return False
    # An open page keeps its hot-reload WebSocket, so it always holds a connection.
    port_hex = f":{urlsplit(state.review_url).port:04X}"
    sockets = [line.split() for line in Path("/proc/net/tcp").read_text().splitlines()[1:]]
    # Fields of `proc_net_tcp(5)`: local address as hex `<ip>:<port>`, remote address, state.
    return any(local.endswith(port_hex) and tcp_state == TCP_ESTABLISHED for _, local, _, tcp_state, *_ in sockets)


def forget(workspace_id: str) -> None:
    """Remove the workspace's preview with its database, ports and state; one that has none is fine."""
    stop_preview(_key(workspace_id))


def _key(workspace_id: str) -> str:
    # The key names a directory and a database.
    if not PREVIEW_ID.match(workspace_id):
        raise PreviewError(f"A workspace id holds only letters, digits and dashes, got {workspace_id!r}")
    return f"{KEY_PREFIX}{workspace_id}"


def _read(key: str) -> LiveState | None:
    try:
        return LiveState.model_validate_json((preview_directory(key) / "state.json").read_text())
    except FileNotFoundError:
        return None


def _live_states() -> list[LiveState]:
    """Every workspace preview's state that can be read."""
    root = state_root()
    states = []
    for entry in root.iterdir() if root.is_dir() else []:  # no preview ever made it
        if not entry.name.startswith(KEY_PREFIX):
            continue
        try:
            state = _read(entry.name)
        except (OSError, ValueError):  # pydantic's ValidationError is a ValueError
            continue
        if state is not None:
            states.append(state)
    return states


def _paths(state: LiveState) -> dict[str, str]:
    return {"repo_path": state.repo, "worktree_path": state.worktree}


def _new_live_state(key: str, config: PreviewConfig, repo: Path, worktree: Path) -> LiveState:
    """Record a preview that holds its ports, agent address and empty database and runs nothing yet. Hold its lock."""
    paths = {"repo_path": str(repo.resolve()), "worktree_path": str(worktree)}
    with shared_lock():
        base = new_state(key, config, paths, with_review_gate=True)
        state = LiveState(
            **base.model_dump(), repo=paths["repo_path"], worktree=paths["worktree_path"], selected_at=time.time(),
            agent_url=base.review_url or base.url, app=config.app, is_stopped=True,
        )
        Path(state.data_dir).mkdir(parents=True, exist_ok=True)
        write_state(state)
    if state.database is not None and config.live.database == "empty":
        try:
            create_empty_database(state.database)
        except PreviewError:
            shutil.rmtree(preview_directory(key), ignore_errors=True)
            raise
    return state


def _make_room_for(selected: LiveState, warm_previews: int) -> None:
    """Stop the least recently selected running previews of *selected*'s repository beyond *warm_previews*.

    *selected* runs also when *warm_previews* is 0. One selected after it stays: its own selection makes room.
    Hold no preview's lock.
    """
    others = [
        state for state in _live_states()
        if state.repo == selected.repo and state.task_id != selected.task_id and not state.is_stopped
    ]
    others.sort(key=lambda state: state.selected_at, reverse=True)
    kept_count = max(warm_previews - 1, 0)
    for state in others[kept_count:]:
        if state.selected_at < selected.selected_at:
            _stop_unless_used_since(state)


def _stop_unless_used_since(seen: LiveState) -> bool:
    """Stop the preview *seen* unless it was selected, kept or stopped since it was read; whether it was stopped."""
    with preview_lock(seen.task_id):
        reap_children()
        state = _read(seen.task_id)
        is_unused_since = state is not None and not state.is_stopped and state.selected_at == seen.selected_at
        if is_unused_since:
            _stop(state)
    return is_unused_since


def _stop(state: LiveState) -> None:
    end_processes(state)
    state.processes = []
    state.is_stopped = True
    write_state(state)
    _drop_copy(state)


def _drop_copy(state: LiveState) -> None:
    """Drop the database of *state* when it is a copy. A failure is added to the preview's error.

    Not raised: it must not keep another workspace from being selected, and the next start or `forget` drops it too.
    """
    if not state.is_database_copied:
        return
    assert state.database is not None  # recorded together with `is_database_copied`
    try:
        drop_database(state.database)
    except PreviewError as exc:
        state.error = f"{state.error}\n{exc}" if state.error else str(exc)
        write_state(state)


def _needs_start(state: LiveState) -> bool:
    """Whether a selection (re)starts *state*: it runs nothing, crashed, or failed before it was ready."""
    if state.is_stopped or state.is_failed or ended_process(state) is not None:
        return True
    if _copy_process(state) is not None:
        return False
    return not state.was_ready and preview_status(state).state == "failed"


def _crash_error(state: LiveState) -> str | None:
    """The error of a process that ended after the preview was ready, None when none did."""
    if state.is_stopped or state.is_failed or not state.was_ready:
        return None
    ended = ended_process(state)
    return None if ended is None else ended_error(ended)


def _restarted_after_crash(key: str) -> LiveState | None:
    """The preview restarted after a crash, unless another worker did so first."""
    with preview_lock(key):
        reap_children()
        state = _read(key)
        crash = None if state is None else _crash_error(state)
        if state is not None and crash is not None:
            _start(state, crash=crash)
    return state


def _copy_process(state: LiveState) -> ProcessState | None:
    """The process that copies the database of *state* and starts its processes, None once it is done."""
    return next((process for process in state.processes if process.name == COPY_PROCESS), None)


def _copying_error(state: LiveState) -> str | None:
    """The error of a process that ended before the copy was done, None when none did."""
    ended = ended_process(state)
    if _copy_process(state) is None or ended is None:
        return None
    if ended.name == COPY_PROCESS:  # a kill, a reboot: it did not record how its work went
        return f"The copy of the database was interrupted, select the preview again{read_log_tail(ended.log)}"
    return ended_error(ended)


def _failed_during_copy(key: str) -> LiveState | None:
    """The preview failed after a process died during its copy, unless that is done or was started again meanwhile."""
    with preview_lock(key):
        reap_children()
        state = _read(key)
        error = None if state is None else _copying_error(state)
        if state is not None and error is not None:
            _fail(state, error)
    return state


def _mark_ready(key: str, started_at: float) -> None:
    """Record that the start at *started_at* became ready; a later start or stop is left as it is."""
    with preview_lock(key):
        state = _read(key)
        is_same_start = state is not None and state.started_at == started_at and not (state.is_stopped or state.is_failed)
        if is_same_start:
            state.was_ready = True
            write_state(state)


def _start(state: LiveState, crash: str | None) -> None:
    """(Re)start *state* in its worktree on its own ports; a failure leaves it `failed` with the reason. Hold its lock.

    *crash* is the error of the crash this start recovers from: it is kept, and so is the database.
    """
    end_processes(state)
    Path(state.data_dir).mkdir(parents=True, exist_ok=True)  # a first start that fails still records its state
    state.processes = []
    state.boot_id = current_boot_id()
    state.started_at = time.time()
    state.is_stopped = state.is_failed = state.was_ready = False
    state.error = crash
    is_fresh_start = crash is None
    try:
        config = _applied_section(state)
        if is_fresh_start and config.live.database == "copy":
            _start_copy(state, config.live.without_rows)  # the copying process does the rest
            return
        if is_fresh_start and state.is_database_copied:
            # The section no longer asks for a copy, and the last one was dropped.
            assert state.database is not None  # recorded together with `is_database_copied`
            create_empty_database(state.database)
            state.is_database_copied = False
        start_processes(state, config, Path(state.worktree), _paths(state), with_review_gate=True)
    except (PreviewError, PreviewNotConfigured) as exc:
        _fail(state, str(exc))


def _applied_section(state: LiveState) -> PreviewConfig:
    """The worktree's section as it is now, taken over into *state* and stored. Hold its lock."""
    config = read_preview_config(Path(state.worktree)).live_variant()
    with shared_lock():
        _keep_ports(state, config)
        state.url = fill_placeholders(config.url, placeholder_values(state, _paths(state)))
        state.ready_timeout_s = config.ready_timeout_s
        state.app = config.app
        write_state(state)
    return config


def _fail(state: LiveState, error: str) -> None:
    """End what runs of *state* and record it as `failed` with *error*. Hold its lock."""
    _leave_processes(state)
    end_processes(state)
    state.processes = []
    state.is_failed = True
    state.error = error
    write_state(state)
    _drop_copy(state)


def _start_copy(state: LiveState, without_rows: list[str]) -> None:
    """Start the process that copies the database and starts the preview's processes."""
    state.database = database_name(state.task_id)
    state.is_database_copied = True
    argv = [sys.executable, "-m", "lib.previews.workspace_preview", state.task_id, *without_rows]
    # The whole environment: the copy may need the backend's `PGPASSWORD`, the preview's processes get their own.
    environment = {**os.environ, "PYTHONPATH": str(SOURCE_ROOT)}
    directory = preview_directory(state.task_id)
    log = directory / f"{COPY_PROCESS}.log"
    state.processes = [spawn_process(COPY_PROCESS, argv, "", directory, environment, log)]
    write_state(state)


def _run_on_copy(key: str, without_rows: list[str]) -> None:
    """In the copying process: make the preview's database a fresh copy and start the preview's processes.

    Those with `keeps_running` start before the copy, as they hold no data, all others once it is complete.
    """
    with preview_lock(key):  # waits until the start that spawned this process has recorded it
        state = _read(key)
        if state is None or not _is_copied_here(state):
            return
        try:
            config = _applied_section(state)
            _start_part(state, config, keeps_running=True)
        except (PreviewError, PreviewNotConfigured) as exc:
            _fail(state, str(exc))
            return
    Thread(target=_compile_page, args=(state.url,), daemon=True).start()
    failure = _copy_failure(state.database, without_rows)
    with preview_lock(key):
        state = _read(key)
        if state is None or not _is_copied_here(state):
            return
        if failure is not None:
            _fail(state, failure)
            return
        state.started_at = time.time()  # `ready_timeout_s` counts from here
        try:
            _start_part(state, config.model_copy(update={"setup": []}), keeps_running=False)
        except PreviewError as exc:
            _fail(state, str(exc))
            return
        _leave_processes(state)
        write_state(state)


def _start_part(state: LiveState, config: PreviewConfig, keeps_running: bool) -> None:
    """Run *config*'s setup, then start only its processes whose `keeps_running` is as given. Hold the preview's lock."""
    gate = config.review_gate
    part = config.model_copy(update={
        "processes": [process for process in config.processes if process.keeps_running is keeps_running],
        "review_gate": gate if gate is not None and gate.keeps_running is keeps_running else None,
    })
    start_processes(state, part, Path(state.worktree), _paths(state), with_review_gate=True)


def _compile_page(url: str) -> None:
    """Request the page until it answers: a development server compiles it only when it is first asked for it."""
    while not responds(url):
        time.sleep(OPEN_POLL_SECONDS)


def _is_copied_here(state: LiveState) -> bool:
    """Whether this process is the one *state* waits for: a stop or a newer start would have replaced it."""
    copy_process = _copy_process(state)
    return copy_process is not None and copy_process.pid == os.getpid()


def _leave_processes(state: LiveState) -> None:
    # The copying process must neither end itself nor count once it is done.
    state.processes = [process for process in state.processes if process.pid != os.getpid()]


def _copy_failure(database: str, without_rows: list[str]) -> str | None:
    """Copy the development database to *database*; the error's text when that fails."""
    try:
        # First, so the disk space of an earlier copy is free again when the new one is measured against it.
        drop_database(database)
        copy_database(preview_server_url(), database, without_rows)
    except (PreviewError, DatabaseCopyError) as exc:
        return str(exc)
    return None


def _keep_ports(state: LiveState, config: PreviewConfig) -> None:
    """Give every name of *config* the port it had, or a new one. Hold `shared_lock`."""
    names = [process.name for process in preview_processes(config, with_review_gate=True)] + config.extra_ports
    new_ports = allocate_ports([name for name in names if name not in state.ports])
    state.ports = {name: state.ports.get(name) or new_ports[name] for name in names}
    state.extra_ports = config.extra_ports


def _answer(
    state: LiveState, preview_state: Literal["starting", "ready", "failed", "stopped"], url: str | None,
    error: str | None = None,
) -> WorkspacePreview:
    return WorkspacePreview(
        state=preview_state, url=url, agent_url=state.agent_url, error=error or state.error, app=state.app,
    )


if __name__ == "__main__":
    # As an interrupt a stop's SIGTERM also cancels a running `CREATE DATABASE`, which the server would else finish
    # after the stop dropped the database.
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        _run_on_copy(sys.argv[1], sys.argv[2:])
    except KeyboardInterrupt:
        sys.exit("The copying process was told to end")
