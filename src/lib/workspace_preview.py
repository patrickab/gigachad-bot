"""Live previews of factory workspaces (contract thread-workspaces), on `lib.factory_preview`'s machinery.

- A preview runs in the workspace's folder itself, so edits hot-reload, with the `preview` section of that folder's
  `factory.yaml` in its live variant (`PreviewConfig.live_variant`), plus its `review_gate` when it has one
- `{repo_path}` is the primary checkout, `{worktree_path}` the workspace's folder; one throwaway database per preview
- State lives beside the task previews' under key `live-<workspace id>`, with the same lock and port range. A preview
  keeps its ports, database and `agent_url` from its first selection until `forget`, also while stopped
- Warm set: per repository the `WARM_PREVIEWS_PER_REPOSITORY` most recently selected previews run; a selection stops
  the least recently selected others of its repository only
- After a preview was ready only a process that ended counts as a crash: one that runs but does not answer is
  reloading and reads `starting`. A crash restarts the preview on the next `status` or `select`, keeping its error;
  a preview that failed before it was ready stays `failed` until `select`
- `select` raises `PreviewError` when a first selection gets no ports or database or the section is invalid; a failed
  setup or process leaves the preview `failed` instead
- All three may block on subprocesses, the database and HTTP: callers run them with `asyncio.to_thread`
"""

from pathlib import Path
import time
from typing import Literal

from pydantic import BaseModel

from lib.factory_preview import (
    _TASK_ID,
    PreviewConfig,
    PreviewError,
    PreviewNotConfigured,
    PreviewState,
    _allocate_ports,
    _boot_id,
    _end_processes,
    _ended_error,
    _ended_process,
    _filled,
    _locked,
    _new_state,
    _placeholder_values,
    _preview_config,
    _preview_processes,
    _reap,
    _start_processes,
    _state_root,
    _status,
    _task_directory,
    _write_state,
    stop_preview,
    through_gate,
)

KEY_PREFIX = "live-"
WARM_PREVIEWS_PER_REPOSITORY = 2


class WorkspacePreview(BaseModel):
    """A workspace's preview: where the browser frames it (`url`) and where a host process reaches it (`agent_url`)."""

    state: Literal["starting", "ready", "failed", "stopped"]
    # None while stopped or failed; reached through the preview gate.
    url: str | None
    # Fixed for the workspace's life, so the address told to the agent stays true.
    agent_url: str
    # The last error with its log tail, kept after an automatic restart.
    error: str | None
    # The repository offers the preview as the whole window ("open as app").
    app: bool


class LiveState(PreviewState):
    """What `state.json` keeps of a workspace's preview besides a task preview's fields.

    - `selected_at` orders the warm set of `repo`
    - `is_stopped`: runs nothing (stopped by the warm set, or never started); ports, database and `agent_url` stay
    - `is_failed`: its last start failed; `error` says why
    - `was_ready`: every process answered since the last start, so a process that ends now crashed
    """

    repo: str
    worktree: str
    selected_at: float
    agent_url: str
    app: bool
    is_stopped: bool = False
    is_failed: bool = False
    was_ready: bool = False
    error: str | None = None


def select(workspace_id: str, repo: Path, worktree: Path) -> WorkspacePreview | None:
    """Mark the workspace the most recently selected of *repo* and start its preview in *worktree* unless it runs.

    None when *worktree*'s `factory.yaml` has no `preview` section.
    """
    key = _key(workspace_id)
    try:
        config = _preview_config(worktree).live_variant()
    except PreviewNotConfigured:
        return None
    with _locked():
        _reap()
        state = _read(key) or _new_live_state(key, config, repo, worktree)
        state.selected_at = time.time()
        _make_room_for(state)
        if _needs_start(state):
            crash = _crash_error(state)
            _start(state, error=crash)
        else:
            _write_state(state)
    return status(workspace_id)


def status(workspace_id: str) -> WorkspacePreview | None:
    """The workspace's preview; None when it was never selected or was forgotten."""
    key = _key(workspace_id)
    _reap()
    state = _read(key)
    if state is not None and _crash_error(state) is not None:
        state = _restarted_after_crash(key)
    if state is None:
        return None
    if state.is_stopped:
        return _answer(state, "stopped", url=None)
    if state.is_failed:
        return _answer(state, "failed", url=None)
    preview = _status(state)
    if preview.state == "ready" and not state.was_ready:
        _mark_ready(key, state.started_at)
    if preview.state == "failed" and state.was_ready:
        # Its processes run but do not all answer: one is reloading an edit.
        return _answer(state, "starting", url=through_gate(state.url))
    return _answer(state, preview.state, url=preview.url, error=preview.error)


def forget(workspace_id: str) -> None:
    """Stop the workspace's preview and drop its database, ports and state; idempotent."""
    stop_preview(_key(workspace_id))


def _key(workspace_id: str) -> str:
    """The state key of the workspace's preview; it names a directory and a database, so the id is checked."""
    if not _TASK_ID.match(workspace_id):
        raise PreviewError(f"A workspace id holds only letters, digits and dashes, got {workspace_id!r}")
    return f"{KEY_PREFIX}{workspace_id}"


def _read(key: str) -> LiveState | None:
    try:
        return LiveState.model_validate_json((_task_directory(key) / "state.json").read_text())
    except FileNotFoundError:
        return None


def _live_states() -> list[LiveState]:
    """Every workspace preview's state that can be read: one bad file must not block a selection."""
    states = []
    for entry in _state_root().iterdir():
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
    """A preview that holds its ports, database and agent address and runs nothing yet. Hold the lock."""
    paths = {"repo_path": str(repo.resolve()), "worktree_path": str(worktree)}
    state = _new_state(key, config, paths, with_review_gate=True)
    return LiveState(
        **state.model_dump(), repo=paths["repo_path"], worktree=paths["worktree_path"], selected_at=time.time(),
        agent_url=state.review_url or state.url, app=config.app, is_stopped=True,
    )


def _make_room_for(selected: LiveState) -> None:
    """Stop the running previews of *selected*'s repository beyond the most recently selected others it leaves room for."""
    others = [
        state for state in _live_states()
        if state.repo == selected.repo and state.task_id != selected.task_id and not state.is_stopped
    ]
    others.sort(key=lambda state: state.selected_at, reverse=True)
    for state in others[WARM_PREVIEWS_PER_REPOSITORY - 1 :]:
        _stop(state)


def _stop(state: LiveState) -> None:
    _end_processes(state)
    state.processes = []
    state.is_stopped = True
    _write_state(state)


def _needs_start(state: LiveState) -> bool:
    """Whether a selection (re)starts *state*: it runs nothing, crashed, or failed before it was ready."""
    if state.is_stopped or state.is_failed or _ended_process(state) is not None:
        return True
    return not state.was_ready and _status(state).state == "failed"


def _crash_error(state: LiveState) -> str | None:
    """The error of a process that ended after the preview was ready, None when none did."""
    if state.is_stopped or state.is_failed or not state.was_ready:
        return None
    ended = _ended_process(state)
    return None if ended is None else _ended_error(ended)


def _restarted_after_crash(key: str) -> LiveState | None:
    """The preview restarted after a crash, unless another worker did so first."""
    with _locked():
        _reap()
        state = _read(key)
        crash = None if state is None else _crash_error(state)
        if state is not None and crash is not None:
            _start(state, error=crash)
    return state


def _mark_ready(key: str, started_at: float) -> None:
    """Record that the start at *started_at* became ready; a later start or stop is left as it is."""
    with _locked():
        state = _read(key)
        is_same_start = state is not None and state.started_at == started_at and not (state.is_stopped or state.is_failed)
        if is_same_start:
            state.was_ready = True
            _write_state(state)


def _start(state: LiveState, error: str | None) -> None:
    """(Re)start *state*'s processes in its worktree on its own ports; a failure leaves it `failed` with the reason.

    Re-reads the worktree's section, so an edited `factory.yaml` applies. Hold the lock.
    """
    _end_processes(state)
    Path(state.data_dir).mkdir(parents=True, exist_ok=True)  # a first start that fails still records its state
    state.processes = []
    state.boot_id = _boot_id()
    state.started_at = time.time()
    state.is_stopped = state.is_failed = state.was_ready = False
    state.error = error
    try:
        config = _preview_config(Path(state.worktree)).live_variant()
        _keep_ports(state, config)
        state.url = _filled(config.url, _placeholder_values(state, _paths(state)))
        state.ready_timeout_s = config.ready_timeout_s
        state.app = config.app
        _start_processes(state, config, Path(state.worktree), _paths(state), with_review_gate=True)
    except (PreviewError, PreviewNotConfigured) as exc:
        _end_processes(state)
        state.processes = []
        state.is_failed = True
        state.error = str(exc)
        _write_state(state)


def _keep_ports(state: LiveState, config: PreviewConfig) -> None:
    """Give every name of *config* the port it had, a new one when it is new, and drop names it no longer has."""
    names = [process.name for process in _preview_processes(config, with_review_gate=True)] + config.extra_ports
    new_ports = _allocate_ports([name for name in names if name not in state.ports])
    state.ports = {name: state.ports.get(name) or new_ports[name] for name in names}
    state.extra_ports = config.extra_ports


def _answer(
    state: LiveState, preview_state: Literal["starting", "ready", "failed", "stopped"], url: str | None,
    error: str | None = None,
) -> WorkspacePreview:
    return WorkspacePreview(
        state=preview_state, url=url, agent_url=state.agent_url, error=error or state.error, app=state.app,
    )
