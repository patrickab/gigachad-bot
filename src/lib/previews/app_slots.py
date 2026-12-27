"""App slots: a pool of warm, running applications whose code is switched to whichever worktree claims one.

- An app is an entry of `preview.apps` in the claiming worktree's `factory.yaml`: a description for agents and the names
  of the `preview` section's processes it runs. Slots are pooled per repository and app
- A slot is a detached git worktree at a fixed path with fixed ports. The path never changes, because a dev server's
  build state is tied to it: a switch checks out the claimant's commit there and hot reload rebuilds what differs
- The claimant's code is a commit of its files as they are (`lib.foundation.git.snapshot_tree`: uncommitted and new ones included,
  nested repositories left out): its branch, index and files stay untouched
- What a switch does beyond the checkout is declared, never derived: `sync` runs a package manager when its lockfile
  changed, a process restarts when a `restart_on` path changed or its command line or environment did. A process without
  `keeps_running` also restarts for every new claimant, whose data is fresh
- `release` resets the data (processes, database, data directory) and so prepares the next claim, which then waits for none of
  it. A slot whose claimant died is reset by the claim that takes it over
- A claim returns once every process answers and, with `version`, the app itself serves the switched commit: the
  version file is written after the checkout, so a watcher that serves it has seen the checkout too. An app that never
  serves it is started cold once
- A claim and a refresh answer the links to sample content that an `on_claim` step left in `links.json` of the data
  directory: a list of `{name, path}`, each path appended to the app's URL. No file, no links
- A failed switch keeps the claim: the claimant fixes its code and refreshes, or releases. What it left undone (packages,
  fresh data, `on_claim`) is on record and made up by the next switch
- A holder's name is good for one claim. `release` marks it released for good (`_released_mark`), which ends a claim or
  refresh of it that still runs, wherever that is; one busy with an install is freed by `maintain` afterwards
- Locks: one lock file per slot for work on it, the runtime's `shared_lock` for choosing a slot and taking ports. Whoever
  needs both takes the slot's first; nothing slow runs under the second
- A claim that needs a cold start next to an app in use waits while memory or CPU is short (`_shortage`), then fails
  with the reason. The first app of a pool always starts
- `maintain` runs on a schedule (`lib.previews.preview_cleanup`): an unused app is frozen, compressed into swap once memory gets
  short, and ended after its `idle_stop_s`, or already after `IDLE_SECONDS` while the machine is scarce of CPU or memory
  (`_is_scarce`). An ended app keeps ports, checkout and database for a quick start, until it is unused for
  `REMOVE_SECONDS`, or for `IDLE_SECONDS` while few preview ports are left. Apps in use are never touched
- A slot `maintain` removes is marked not built first, under both locks: no claim picks it from then on, and its slow
  removal holds its own lock alone. Its state goes last, so its name and ports stay taken until nothing of it is left
- What an app takes to start and which free memory counts as short are the `app...Mb` entries of `lib.foundation.machine_settings`,
  read once per claim and `maintain` run, before anything is touched: a refused machine file changes nothing
- A slot's processes run in a systemd slice of their own: it is what gets frozen, and they outlive the service that
  started them. Without a systemd user manager they run as plain children and are never frozen
- State key `slot-<app>-<repository hash>-<number>` in `lib.previews.preview_runtime`'s state root; ports, database, processes and
  readiness are that module's
- Everything blocks on subprocesses, the database and HTTP. `factory/preview.sh app ...` runs `_main` for the factory
"""

import argparse
from collections.abc import Iterator
from contextlib import contextmanager, suppress
import fcntl
from fnmatch import fnmatchcase
import hashlib
import http.client
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import urllib.error

from pydantic import BaseModel, Field, TypeAdapter, ValidationError

from lib.foundation.git import GitError, main_checkout, snapshot_tree
from lib.foundation.machine_settings import MachineFileError, MachineSettings, MachineSettingsUnavailable, machine_settings
from lib.previews.preview_runtime import (
    DIRECT_OPENER,
    AppConfig,
    PreviewConfig,
    PreviewError,
    PreviewNotConfigured,
    PreviewProcess,
    PreviewState,
    ProcessState,
    allocate_ports,
    create_empty_database,
    current_boot_id,
    drop_database,
    ended_error,
    ended_process,
    fill_placeholders,
    new_state,
    own_groups,
    placeholder_values,
    preview_directory,
    preview_processes,
    process_environment,
    process_stat,
    read_log_tail,
    read_preview_config,
    responds,
    run_setup,
    shared_lock,
    signal_groups,
    spawn_process,
    state_root,
    still_runs,
    wait_until_gone,
    write_state,
)

KEY_PREFIX = "slot-"
# How long a warm app may take to serve the commit it was switched to before it is started cold.
SWITCH_TIMEOUT_SECONDS = 30.0
POLL_SECONDS = 0.05
# Steady server errors on the version URL for this long are the claimant's code, e.g. a page that does not compile.
BROKEN_SECONDS = 5.0
KILL_WAIT_SECONDS = 5.0
# Share of the last 10 s in which some process waited for a CPU, in percent. Load 21 on 20 cores gave 13.
CPU_WAIT_PERCENT = 60.0
SHORTAGE_WAIT_SECONDS = 120.0
SHORTAGE_POLL_SECONDS = 2.0
# Unused this long, an app is idle: frozen, or ended while CPU or memory is scarce.
IDLE_SECONDS = 300
# Unused this long, an ended app is removed.
REMOVE_SECONDS = 6 * 3600
# With fewer free ports ended apps are removed early. A preview of this repository takes 6.
PORT_RESERVE = 20
# A claim nobody used for this long is taken back.
CLAIM_EXPIRY_SECONDS = 1800
# Longer than any claim command can run: until then one of a released holder may still be about to take a slot.
RELEASED_MARK_SECONDS = 86_400
RECLAIM_CHUNK_MB = 256
SLICE_PARENT = "appslots"


class SlotState(PreviewState):
    """What `state.json` keeps of a slot.

    - `commit` is what its checkout holds, `launches` a hash per running process of the command and environment it got
    - `holder` names the claimant, None when free; a claim whose `holder_pid` no longer runs counts as free
    - `is_new_claim`: no switch for this holder got through its data, packages and `on_claim` yet
    - `unsynced_files` changed since the packages were last synced: a failed sync is repeated
    - `is_clean`: the database and data directory are fresh and no process has used them
    - `is_built`: checkout and packages are there; `is_starting`: its claim waits for a cold start
    - `is_frozen`, `is_compressed`: what `maintain` did to it since its last use
    """

    app: str
    repo: str
    commit: str
    launches: dict[str, str] = Field(default_factory=dict)
    holder: str | None = None
    holder_pid: int | None = None
    holder_start_ticks: int | None = None
    is_new_claim: bool = False
    unsynced_files: list[str] = Field(default_factory=list)
    is_clean: bool = False
    is_built: bool = False
    is_starting: bool = False
    is_frozen: bool = False
    is_compressed: bool = False
    used_at: float


class SeededLink(BaseModel):
    """An entry of `links.json`: `path` is appended to the app's URL."""

    name: str
    path: str


class AppLink(BaseModel):
    name: str
    url: str


class Claimed(BaseModel):
    """A slot serving its claimant's code: `url` is what the claimant opens, `links` lead to its sample content."""

    slot: str
    app: str
    url: str
    commit: str
    restarted: list[str]
    seconds: float
    links: list[AppLink]


def apps(worktree: Path) -> dict[str, str]:
    """Name and description of every app *worktree*'s `factory.yaml` defines."""
    try:
        return {name: app.description for name, app in read_preview_config(worktree).apps.items()}
    except PreviewNotConfigured:
        return {}


def claim(app: str, holder: str, worktree: Path, holder_pid: int | None = None) -> Claimed:
    """Give *holder* a slot of *app* serving *worktree*'s current files. A holder that has one already gets it refreshed.

    `PreviewError` when no slot is free and none may be added, or the app does not come up.
    """
    started_at = time.monotonic()
    settings = _machine_settings()
    repo = _repository(worktree)
    config = _app_config(worktree, app)
    commit = snapshot(worktree)
    has_made_room = False
    while True:
        with shared_lock():
            _refuse_released(holder)
            held = _held(repo, app, holder)
            if held is not None:
                break
            state = _choose(repo, app, commit, config)
            is_cold = state is None or not _is_running(state)
            shortage = _shortage(repo, app, settings) if is_cold else None
            if shortage is None:
                state = state or _new_slot(repo, app, commit, config)
                state.is_clean = state.is_clean and state.holder is None
                state.holder, state.holder_pid = holder, holder_pid
                state.holder_start_ticks = _start_ticks(holder_pid)
                state.is_new_claim = True
                state.is_starting = is_cold
                state.used_at = time.time()
                write_state(state)
                held = state.task_id
                break
        if not has_made_room and _available_memory_mb() < settings.app_start_mb + settings.app_reserve_mb:
            has_made_room = True
            _end_unused(1)
            continue
        if time.monotonic() - started_at > SHORTAGE_WAIT_SECONDS:
            raise PreviewError(shortage)
        time.sleep(SHORTAGE_POLL_SECONDS)
    return _serve(held, holder, commit, config, started_at)


def refresh(app: str, holder: str, worktree: Path) -> Claimed:
    """Switch the slot *holder* has to *worktree*'s current files, keeping its data."""
    started_at = time.monotonic()
    repo = _repository(worktree)
    key = _held(repo, app, holder)
    if key is None:
        raise PreviewError(f"You hold no {app} app: claim it first")
    return _serve(key, holder, snapshot(worktree), _app_config(worktree, app), started_at)


def release(holder: str, app: str | None = None) -> list[str]:
    """Free the slots of *holder*, of *app* only when given; the slots freed. Nothing to free is fine.

    Without *app* the holder is done for good: a claim of it that still runs gives up.
    """
    if app is None:
        with shared_lock():
            _released_mark(holder).touch()
    released = []
    for candidate in _states():
        if candidate.holder != holder or app not in (None, candidate.app):
            continue
        with _slot_lock(candidate.task_id):
            state = _read(candidate.task_id)
            if state is None or state.holder != holder:
                continue
            _reset_data(state)
            _free(state)
            released.append(state.task_id)
    return released


def visit(app: str, holder: str, worktree: Path) -> str:
    """The URL of the *app* that *holder* has, its claim kept from expiring."""
    key = _held(_repository(worktree), app, holder)
    if key is None:
        raise PreviewError(f"You hold no {app} app: claim it first")
    with _slot_lock(key):
        state = _read(key)
        if state is None or state.holder != holder:
            raise PreviewError("The app was taken back: claim it again")
        state.used_at = time.time()
        write_state(state)
        return state.review_url or state.url


def maintain() -> dict[str, str]:
    """Bring every slot nobody uses to the stage its idle time and the free memory ask for; what was done, per slot.

    A slot someone works on is left for the next run.
    """
    settings = _machine_settings()
    done = {}
    for mark in state_root().glob("released-*"):
        if time.time() - mark.stat().st_mtime > RELEASED_MARK_SECONDS:
            mark.unlink(missing_ok=True)
    for candidate in sorted(_states(), key=lambda state: state.used_at):
        is_to_be_removed = False
        with _free_slot(candidate.task_id) as state:
            if state is None:
                continue
            idle_seconds = time.time() - state.used_at
            if state.holder is not None:
                _thaw(state)
                _reset_data(state)
                _free(state)
                done[state.task_id] = "released"
            elif not state.is_built or (not state.processes and _is_removal_due(idle_seconds)):
                state.is_built = False
                write_state(state)
                is_to_be_removed = True
            elif not state.processes:
                continue
            elif idle_seconds > _idle_seconds(state) or (idle_seconds > IDLE_SECONDS and _is_scarce(settings)):
                _end(state, {process.name for process in state.processes})
                done[state.task_id] = "stopped"
            elif idle_seconds > IDLE_SECONDS and not state.is_frozen and _set_frozen(state, True):
                state.is_frozen = True
                write_state(state)
                done[state.task_id] = "frozen"
        if is_to_be_removed:
            _remove_unbuilt(candidate.task_id)
            done[candidate.task_id] = "removed"
            continue
        if _available_memory_mb() < settings.app_compress_below_mb and _compress(candidate.task_id):
            done[candidate.task_id] = "compressed"
    return done


def _remove_unbuilt(key: str) -> None:
    """Remove the slot *key* unless another worker did and a claim took its name since."""
    with _slot_lock(key):
        state = _read(key)
        if state is not None and state.holder is None and not state.is_built:
            _remove(state)


def _is_removal_due(idle_seconds: float) -> bool:
    """Whether an ended app unused for *idle_seconds* is to give up its ports, checkout and database."""
    return idle_seconds > REMOVE_SECONDS or (idle_seconds > IDLE_SECONDS and _are_ports_scarce())


def _are_ports_scarce() -> bool:
    """Whether fewer than `PORT_RESERVE` preview ports are free. Allocating only finds ports, a written state takes them."""
    try:
        allocate_ports([f"reserve{number}" for number in range(PORT_RESERVE)])
    except PreviewError:
        return True
    return False


def _end_unused(count: int) -> None:
    """End the *count* longest unused apps of every pool, for the memory they hold."""
    for candidate in sorted(_states(), key=lambda state: state.used_at):
        if count <= 0:
            return
        with _free_slot(candidate.task_id) as state:
            if state is not None and state.holder is None and state.processes:
                _end(state, {process.name for process in state.processes})
                count -= 1


def _compress(key: str) -> bool:
    """Move the memory of the frozen, unused slot *key* to swap; whether it all went.

    In small steps, each under the slot's lock alone: a claim waits for one step, then finds the rest untouched.
    """
    while True:
        with _slot_lock(key):
            state = _read(key)
            if state is None or _is_held(state) or not state.is_frozen or state.is_compressed:
                return False
            try:
                (_cgroup(state) / "memory.reclaim").write_text(f"{RECLAIM_CHUNK_MB}M")
            except OSError:  # nothing left that can go, or no swap
                break
        time.sleep(POLL_SECONDS)
    with _free_slot(key) as state:
        if state is None:
            return False
        state.is_compressed = True
        write_state(state)
        return True


def remove(key: str) -> None:
    """End the slot *key* whoever holds it: processes, database, checkout and state."""
    with _slot_lock(key):
        state = _read(key)
        if state is not None:
            _remove(state)


def snapshot(worktree: Path) -> str:
    """A commit of *worktree*'s files as they are now, HEAD itself when nothing differs from it."""
    head = _git(worktree, "rev-parse", "HEAD")
    try:
        tree = snapshot_tree(worktree)
    except GitError as error:
        raise PreviewError(f"git snapshot failed in {worktree}: {str(error)[-600:]}") from error
    if tree == _git(worktree, "rev-parse", "HEAD^{tree}"):
        return head
    identity = ["-c", "user.name=app-slots", "-c", "user.email=app-slots@localhost"]
    # Fixed dates: the same files give the same commit, so a refresh without edits switches nothing.
    dates = {"GIT_AUTHOR_DATE": "@0 +0000", "GIT_COMMITTER_DATE": "@0 +0000"}
    return _git(worktree, *identity, "commit-tree", tree, "-p", head, "-m", "App slot snapshot", environment=dates)


def _serve(key: str, holder: str, commit: str, config: PreviewConfig, started_at: float) -> Claimed:
    """Bring slot *key* to *commit* and wait until it serves it."""
    with _slot_lock(key):
        with shared_lock():  # a claim close to its expiry is not given away while it is served
            state = _read(key)
            if state is None or state.holder != holder:
                raise PreviewError("The app was taken back: claim it again")
            state.used_at = time.time()
            write_state(state)
        try:
            return _serve_locked(state, commit, config, started_at)
        finally:
            if state.is_starting and preview_directory(key).is_dir():
                state.is_starting = False
                write_state(state)


def _serve_locked(state: SlotState, commit: str, config: PreviewConfig, started_at: float) -> Claimed:
    _thaw(state)
    if not state.is_built:
        _build(state, commit, config)
    app = config.apps[state.app]
    restarted, is_synced = _switch(state, commit, config, app)
    is_cold = len(restarted) == len(preview_processes(config, with_review_gate=True))
    if not _wait_until_serving(state, config, app, is_cold, is_synced):
        _end(state, {process.name for process in state.processes})
        restarted = _start_missing(state, config)
        if not _wait_until_serving(state, config, app, is_cold=True):
            raise PreviewError(f"The app runs but does not serve the current code{_logs(state)}")
    state.used_at = time.time()
    write_state(state)
    url = state.review_url or state.url
    return Claimed(
        slot=state.task_id, app=state.app, url=url, commit=commit, restarted=restarted,
        seconds=round(time.monotonic() - started_at, 2), links=_links(state, url),
    )


def _links(state: SlotState, url: str) -> list[AppLink]:
    """The links the app's setup left in its data directory, joined to *url*."""
    file = Path(state.data_dir) / "links.json"
    if not file.exists():
        return []
    try:
        seeded = TypeAdapter(list[SeededLink]).validate_json(file.read_bytes())
    except ValidationError as exc:
        raise PreviewError(f"{file} is not a list of links with `name` and `path`: {exc}") from exc
    return [AppLink(name=link.name, url=url + link.path) for link in seeded]


def _switch(state: SlotState, commit: str, config: PreviewConfig, app: AppConfig) -> tuple[list[str], bool]:
    """Check *commit* out under the running processes, sync packages, restart what has to.

    The processes started, and whether packages were synced.
    """
    checkout = _checkout(state)
    changed = _changed_files(checkout, state.commit, commit)
    processes = preview_processes(config, with_review_gate=True)
    literal_paths = {path for process in processes for path in process.restart_on or []}
    before = {path: _file_hash(checkout / path) for path in literal_paths}
    launches = _launches(state, config)
    stale = {process.name for process in state.processes if not still_runs(state, process)} | {
        process.name for process in processes
        if (state.is_new_claim and not process.keeps_running)
        or _matches(changed, process.restart_on)
        or state.launches.get(process.name) != launches[process.name]
    }
    _end(state, stale)
    if state.is_new_claim and not state.is_clean:
        _reset_data(state)
    _git(checkout, "checkout", "--force", "--detach", "--quiet", commit)
    state.commit = commit
    state.unsynced_files = sorted(changed.union(state.unsynced_files))
    state.is_clean = False
    write_state(state)
    values = placeholder_values(state, _paths(state))
    syncs = [rule.run for rule in app.sync if _matches(set(state.unsynced_files), rule.when)]
    try:
        _run(syncs + (app.on_claim if state.is_new_claim else []), state, config, values)
    finally:
        # Installed files are not in the git diff, e.g. the framework's own package after a sync, even a failed one.
        installed = {path for path in literal_paths if _file_hash(checkout / path) != before[path]}
        _end(state, {process.name for process in processes if _matches(installed, process.restart_on)})
    state.is_new_claim, state.unsynced_files = False, []
    write_state(state)
    if app.version is not None:
        file = checkout / app.version.file
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(app.version.content.replace("{commit}", commit))
    return _start_missing(state, config), bool(syncs)


def _start_missing(state: SlotState, config: PreviewConfig) -> list[str]:
    """Start every process of *config* that does not run, in its order; their names."""
    values = placeholder_values(state, _paths(state))
    environment = process_environment(config, values)
    launches = _launches(state, config)
    running = {process.name for process in state.processes}
    started = []
    state.boot_id = current_boot_id()
    for process in preview_processes(config, with_review_gate=True):
        if process.name in running:
            continue
        argv = [fill_placeholders(argument, values) for argument in process.argv]
        log = preview_directory(state.task_id) / f"{process.name}.log"
        try:
            state.processes.append(spawn_process(
                process.name, _in_slice(state, argv), fill_placeholders(process.ready_url, values), _checkout(state),
                {**environment, **_manager_environment()}, log,
            ))
        except OSError as exc:
            raise PreviewError(f"The app process {process.name} did not start: {exc}") from exc
        state.launches[process.name] = launches[process.name]
        write_state(state)
        started.append(process.name)
    return started


def _wait_until_serving(state: SlotState, config: PreviewConfig, app: AppConfig, is_cold: bool, is_synced: bool = False) -> bool:
    """Whether the app serves its commit in time; False asks for a cold start.

    `PreviewError` when the claim is released meanwhile, a process ends or does not answer in time, or the version URL
    keeps answering with server errors. After a package sync such errors may be the running process's own, which a cold start ends.
    """
    timeout_seconds = config.ready_timeout_s if is_cold else SWITCH_TIMEOUT_SECONDS
    deadline = time.monotonic() + timeout_seconds
    version_url = app.version and fill_placeholders(app.version.url, placeholder_values(state, _paths(state)))
    silent = list(state.processes)
    broken_since: float | None = None
    while True:
        _refuse_released(state.holder)
        ended = ended_process(state)
        if ended is not None:
            raise PreviewError(ended_error(ended))
        status, body = (200, state.commit) if version_url is None else _answer(version_url)
        # The version first: a page answered before the watcher saw the checkout is the previous code's.
        if body == state.commit:
            silent = [process for process in silent if not responds(process.ready_url)]
            if not silent:
                return True
        now = time.monotonic()
        broken_since = (broken_since or now) if status >= 500 else None
        if broken_since is not None and now - broken_since > BROKEN_SECONDS:
            if is_synced and not is_cold:
                return False
            raise PreviewError(f"The app answers with an error{_logs(state, _version_processes(state, app))}")
        if now > deadline:
            if body != state.commit and not is_cold:
                return False
            names = ", ".join(process.name for process in silent)
            raise PreviewError(f"The app did not answer within {timeout_seconds:.0f} s: {names}{_logs(state, silent)}")
        time.sleep(POLL_SECONDS if status == 200 else 5 * POLL_SECONDS)


def _version_processes(state: SlotState, app: AppConfig) -> list[ProcessState]:
    """The processes that answer the app's version URL, by the ports it names."""
    url = app.version.url if app.version else ""
    return [process for process in state.processes if f"{{port.{process.name}}}" in url]


def _answer(url: str) -> tuple[int, str]:
    """Status and start of the body *url* answers with, status 0 without an answer."""
    try:
        with DIRECT_OPENER.open(url, timeout=10) as response:
            return response.status, response.read(200).decode(errors="replace").strip()
    except urllib.error.HTTPError as exc:
        return exc.code, ""
    except (urllib.error.URLError, http.client.HTTPException, OSError, ValueError):
        return 0, ""


def _choose(repo: str, app: str, commit: str, config: PreviewConfig) -> SlotState | None:
    """The free slot that reaches *commit* cheapest: a running one, then without package changes, then the fewest files."""
    rules = [pattern for rule in config.apps[app].sync for pattern in rule.when]

    def cost(state: SlotState) -> tuple[bool, bool, int]:
        changed = _changed_files(_checkout(state), state.commit, commit).union(state.unsynced_files)
        return not _is_running(state), _matches(changed, rules), len(changed)

    free = [state for state in _pool(repo, app) if state.is_built and not _is_held(state) and _checkout(state).is_dir()]
    return min(free, key=cost, default=None)


def _machine_settings() -> MachineSettings:
    """This machine's settings, a failure to read them as the `PreviewError` a claimant is told."""
    try:
        return machine_settings()
    except (MachineFileError, MachineSettingsUnavailable) as exc:
        raise PreviewError(str(exc)) from exc


def _shortage(repo: str, app: str, settings: MachineSettings) -> str | None:
    """Why no app may start cold now, None when one may: always while no other of its pool is in use.

    A further app needs its start memory and the reserve available, those starting already counted.
    """
    holders = [str(state.holder) for state in _pool(repo, app) if _is_held(state)]
    if not holders:
        return None
    starting_count = sum(state.is_starting and _is_held(state) for state in _states())
    available_mb = _available_memory_mb() - starting_count * settings.app_start_mb
    in_use = f"Every running {app} app is in use ({', '.join(holders)})"
    if available_mb < settings.app_start_mb + settings.app_reserve_mb:
        return f"{in_use} and memory is too short for another: try again later"
    if _cpu_wait_percent() > CPU_WAIT_PERCENT:
        return f"{in_use} and the CPU is too busy to start another: try again later"
    return None


def _new_slot(repo: str, app: str, commit: str, config: PreviewConfig) -> SlotState:
    """The record of a further slot, its ports taken; `_build` makes the rest. Hold `shared_lock`."""
    prefix = f"{KEY_PREFIX}{app}-{hashlib.sha1(repo.encode()).hexdigest()[:8]}-"
    taken = {state.task_id for state in _pool(repo, app)}
    key = next(key for number in range(1, 1000) if (key := f"{prefix}{number}") not in taken)
    directory = preview_directory(key)
    shutil.rmtree(directory, ignore_errors=True)  # a slot whose state is gone or unreadable
    directory.mkdir(parents=True)
    base = new_state(key, config, {"repo_path": repo, "worktree_path": str(directory / "checkout")}, with_review_gate=True)
    return SlotState(**base.model_dump(), app=app, repo=repo, commit=commit, used_at=time.time())


def _build(state: SlotState, commit: str, config: PreviewConfig) -> None:
    """Checkout, packages and data of a new slot. A failure removes it; what cannot go now, `maintain` removes."""
    try:
        _git(Path(state.repo), "worktree", "prune")
        _git(Path(state.repo), "worktree", "add", "--detach", "--quiet", str(_checkout(state)), commit)
        values = placeholder_values(state, _paths(state))
        _run(config.setup + [rule.run for rule in config.apps[state.app].sync], state, config, values)
        _reset_data(state)
    except Exception:
        with shared_lock():
            _free(state)
        with suppress(PreviewError):
            _remove(state)
        raise
    state.is_built = True
    write_state(state)


def _run(commands: list[list[str]], state: SlotState, config: PreviewConfig, values: dict[str, str]) -> None:
    filled = [[fill_placeholders(argument, values) for argument in argv] for argv in commands]
    run_setup(filled, _checkout(state), process_environment(config, values), preview_directory(state.task_id) / "setup.log")


def _reset_data(state: SlotState) -> None:
    """End what uses the slot's data, then make database and data directory anew."""
    _end(state, {process.name for process in state.processes if process.name not in _kept_names(state)})
    if state.database is not None:
        create_empty_database(state.database)
    shutil.rmtree(state.data_dir, ignore_errors=True)
    Path(state.data_dir).mkdir(parents=True)
    state.is_clean = True


def _kept_names(state: SlotState) -> set[str]:
    """The processes that serve every claimant, by the slot's own `factory.yaml`; none when it cannot be read."""
    try:
        config = _app_config(_checkout(state), state.app)
    except PreviewError:
        return set()
    return {process.name for process in preview_processes(config, with_review_gate=True) if process.keeps_running}


def _free(state: SlotState) -> None:
    state.is_starting = False
    state.holder = state.holder_pid = state.holder_start_ticks = None
    state.used_at = time.time()
    write_state(state)


def _end(state: SlotState, names: set[str]) -> None:
    """End the processes *names* at once: what they hold is throwaway data or build output."""
    ending = [process for process in state.processes if process.name in names]
    if not ending:
        return
    groups = own_groups(state.model_copy(update={"processes": ending}))
    signal_groups(groups, signal.SIGKILL)
    if not wait_until_gone(groups, KILL_WAIT_SECONDS):
        raise PreviewError(f"The app processes {', '.join(sorted(names))} did not end")
    state.processes = [process for process in state.processes if process.name not in names]
    if not state.processes:
        state.is_frozen = state.is_compressed = False
    write_state(state)


def _remove(state: SlotState) -> None:
    """Remove all the slot has. Hold its lock alone: the slow part must not keep other previews waiting."""
    _end(state, {process.name for process in state.processes})
    if state.database is not None:
        drop_database(state.database)
    shutil.rmtree(_checkout(state), ignore_errors=True)
    shutil.rmtree(state.data_dir, ignore_errors=True)
    with shared_lock():
        shutil.rmtree(preview_directory(state.task_id), ignore_errors=True)
    _git(Path(state.repo), "worktree", "prune")
    if _manager_environment():  # an emptied slice stays loaded
        subprocess.run(
            ["systemctl", "--user", "stop", _slice(state)], env={**os.environ, **_manager_environment()},
            stdin=subprocess.DEVNULL, capture_output=True, check=False,
        )


def _slice(state: SlotState) -> str:
    """The slot's systemd slice; a `-` in a slice name would mean a level of its own."""
    return f"{SLICE_PARENT}-{state.task_id.replace('-', '_')}.slice"


def _cgroup(state: SlotState) -> Path:
    uid = os.getuid()
    manager = Path(f"/sys/fs/cgroup/user.slice/user-{uid}.slice/user@{uid}.service")
    return manager / f"{SLICE_PARENT}.slice" / _slice(state)


def _manager_environment() -> dict[str, str]:
    """What `systemd-run --user` needs to find the user manager; empty without one."""
    runtime = Path(f"/run/user/{os.getuid()}")
    if not (runtime / "bus").exists() or shutil.which("systemd-run") is None:
        return {}
    return {"XDG_RUNTIME_DIR": str(runtime), "DBUS_SESSION_BUS_ADDRESS": f"unix:path={runtime}/bus"}


def _in_slice(state: SlotState, argv: list[str]) -> list[str]:
    """*argv* started in the slot's slice. `--scope` becomes the command itself, so its pid is the recorded one."""
    if not _manager_environment():
        return argv
    return ["systemd-run", "--user", "--scope", "--quiet", "--collect", f"--slice={_slice(state)}", "--", *argv]


def _set_frozen(state: SlotState, is_frozen: bool) -> bool:
    """Freeze or thaw the slot's processes; whether it has a cgroup to do that with."""
    try:
        (_cgroup(state) / "cgroup.freeze").write_text("1" if is_frozen else "0")
    except OSError:
        return False
    return True


def _thaw(state: SlotState) -> None:
    """Whatever the state says: a start in a slice left frozen would hang."""
    _set_frozen(state, False)
    state.is_frozen = state.is_compressed = False


def _app_config(worktree: Path, app: str) -> PreviewConfig:
    """*worktree*'s `preview` section reduced to the processes of *app*. The others' ports stay, `env` may name them."""
    try:
        config = read_preview_config(worktree)
    except PreviewNotConfigured as exc:
        raise PreviewError(str(exc)) from exc
    definition = config.apps.get(app)
    if definition is None:
        raise PreviewError(f"There is no app {app!r}; defined are: {', '.join(config.apps) or 'none'}")

    def as_slot(process: PreviewProcess) -> PreviewProcess:
        argv = definition.argv.get(process.name)
        return process if argv is None else process.model_copy(update={"argv": argv})

    left_out = [process.name for process in config.processes if process.name not in definition.processes]
    return config.model_copy(update={
        "processes": [as_slot(process) for process in config.processes if process.name in definition.processes],
        "review_gate": config.review_gate and as_slot(config.review_gate),
        "extra_ports": config.extra_ports + left_out,
    })


def _launches(state: SlotState, config: PreviewConfig) -> dict[str, str]:
    """Per process a hash of what it is started with. Ports a changed section added are taken for the slot first."""
    processes = preview_processes(config, with_review_gate=True)
    names = [process.name for process in processes] + config.extra_ports
    missing = [name for name in names if name not in state.ports]
    if missing:
        with shared_lock():
            state.ports.update(allocate_ports(missing))
            write_state(state)
    values = placeholder_values(state, _paths(state))
    environment = {name: fill_placeholders(value, values) for name, value in config.env.items()}

    def launch_hash(process: PreviewProcess) -> str:
        argv = [fill_placeholders(argument, values) for argument in process.argv]
        return hashlib.sha1(json.dumps([argv, environment]).encode()).hexdigest()

    return {process.name: launch_hash(process) for process in processes}


def _paths(state: SlotState) -> dict[str, str]:
    return {"repo_path": state.repo, "worktree_path": str(_checkout(state))}


def _checkout(state: SlotState) -> Path:
    return preview_directory(state.task_id) / "checkout"


def _repository(worktree: Path) -> str:
    repo = main_checkout(worktree)
    if repo is None:
        raise PreviewError(f"{worktree} is not in a git work tree")
    return str(repo)


def _changed_files(checkout: Path, old: str, new: str) -> set[str]:
    return set(_git(checkout, "diff", "--name-only", "--no-renames", old, new).splitlines())


def _matches(files: set[str], patterns: list[str] | None) -> bool:
    """Whether a file matches a pattern, `*` spanning directories. No patterns declared (None): any file does."""
    if patterns is None:
        return bool(files)
    return any(fnmatchcase(file, pattern) for file in files for pattern in patterns)


def _file_hash(file: Path) -> str | None:
    try:
        return hashlib.sha1(file.read_bytes()).hexdigest()
    except OSError:
        return None


def _held(repo: str, app: str, holder: str) -> str | None:
    return next((state.task_id for state in _pool(repo, app) if state.holder == holder and _is_held(state)), None)


def _released_mark(holder: str) -> Path:
    """The file that says *holder* released its claim, kept for `RELEASED_MARK_SECONDS`."""
    return state_root() / f"released-{hashlib.sha1(holder.encode()).hexdigest()}"


def _refuse_released(holder: str | None) -> None:
    if holder is not None and _released_mark(holder).exists():
        raise PreviewError("The claim was released")


def _is_running(state: SlotState) -> bool:
    return bool(state.processes) and ended_process(state) is None


def _is_held(state: SlotState) -> bool:
    if state.holder is None or time.time() - state.used_at > CLAIM_EXPIRY_SECONDS:
        return False
    if state.holder_pid is None:
        return True
    return state.boot_id == current_boot_id() and _start_ticks(state.holder_pid) == state.holder_start_ticks


def _start_ticks(pid: int | None) -> int | None:
    stat = process_stat(pid) if pid is not None else None
    return None if stat is None or stat[0] == "Z" else stat[2]


def _idle_seconds(state: SlotState) -> int:
    try:
        return _app_config(_checkout(state), state.app).apps[state.app].idle_stop_s
    except PreviewError:
        return 0


def _available_memory_mb() -> int:
    lines = Path("/proc/meminfo").read_text().splitlines()
    return next(int(line.split()[1]) // 1024 for line in lines if line.startswith("MemAvailable:"))


def _is_scarce(settings: MachineSettings) -> bool:
    """More work than cores or too little free memory; the same rule closes thread browsers (genai-host, `isMachineScarce`)."""
    return _load() > settings.cores or _available_memory_mb() < settings.app_stop_below_mb


def _load() -> float:
    return os.getloadavg()[0]


def _cpu_wait_percent() -> float:
    """`some avg10` of the kernel's CPU pressure, 0 on a kernel without it."""
    try:
        first = Path("/proc/pressure/cpu").read_text().split()
    except OSError:
        return 0.0
    return float(first[1].removeprefix("avg10="))


def _logs(state: SlotState, processes: list[ProcessState] | None = None) -> str:
    return "".join(f"\n[{process.name}]{read_log_tail(process.log)}" for process in (processes or state.processes))


def _pool(repo: str, app: str) -> list[SlotState]:
    return [state for state in _states() if state.repo == repo and state.app == app]


def _states() -> list[SlotState]:
    keys = sorted(entry.name for entry in state_root().glob(f"{KEY_PREFIX}*") if entry.is_dir())
    return [state for key in keys if (state := _read(key)) is not None]


def _read(key: str) -> SlotState | None:
    try:
        return SlotState.model_validate_json((preview_directory(key) / "state.json").read_text())
    except (FileNotFoundError, ValidationError):
        return None


@contextmanager
def _slot_lock(key: str) -> Iterator[None]:
    """Hold slot *key* for a switch, a reset or its end. The file lies beside the slot, whose directory may go."""
    with (state_root() / f"{key}.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


@contextmanager
def _free_slot(key: str) -> Iterator[SlotState | None]:
    """Hold slot *key* and `shared_lock` while nobody has it, a released holder included, so no claim picks it meanwhile;
    None when someone does or works on it."""
    with (state_root() / f"{key}.lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield None
            return
        with shared_lock():
            state = _read(key)
            is_released = state is not None and state.holder is not None and _released_mark(state.holder).exists()
            yield None if state is None or (_is_held(state) and not is_released) else state


def _git(directory: Path, *arguments: str, environment: dict[str, str] | None = None) -> str:
    """git's output in *directory*, no repository hook run. `PreviewError` with git's message when it fails."""
    completed = subprocess.run(
        ["git", "-c", "core.hooksPath=/dev/null", *arguments], cwd=directory, env={**os.environ, **(environment or {})},
        stdin=subprocess.DEVNULL, capture_output=True, text=True, check=False,
    )
    if completed.returncode != 0:
        raise PreviewError(f"git {' '.join(arguments[:2])} failed in {directory}: {completed.stderr.strip()[-600:]}")
    return completed.stdout.strip()


def _main(arguments: list[str]) -> int:
    """One slot action, its answer as a JSON line on stdout; a `PreviewError` goes to stderr with exit 1."""
    parser = argparse.ArgumentParser(prog="app_slots")
    parser.add_argument("action", choices=["apps", "claim", "refresh", "release", "visit", "status", "maintain", "remove"])
    parser.add_argument("--app")
    parser.add_argument("--holder", default="")
    parser.add_argument("--worktree", type=Path, default=Path.cwd())
    parser.add_argument("--pid", type=int, help="the claim ends with this process")
    parser.add_argument("--slot", default="")
    options = parser.parse_args(arguments)
    if options.action in ("claim", "refresh", "visit", "release") and not options.holder:
        parser.error("--holder is required")
    if options.action in ("claim", "refresh", "visit") and not options.app:
        parser.error("--app is required")
    try:
        match options.action:
            case "apps":
                answer = apps(options.worktree)
            case "claim":
                answer = claim(options.app, options.holder, options.worktree, options.pid).model_dump()
            case "refresh":
                answer = refresh(options.app, options.holder, options.worktree).model_dump()
            case "release":
                answer = release(options.holder, options.app)
            case "visit":
                answer = visit(options.app, options.holder, options.worktree)
            case "maintain":
                answer = maintain()
            case "remove":
                answer = remove(options.slot)
            case _:
                shown = {"task_id", "app", "holder", "commit", "used_at", "is_frozen", "is_compressed"}
                answer = [state.model_dump(include=shown) for state in _states()]
    except PreviewError as exc:
        print(exc, file=sys.stderr)
        return 1
    print(json.dumps(answer), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
