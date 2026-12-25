"""On-demand previews of a factory task's code, and where the browser reaches them.

- A preview runs in `<state dir>/<task id>/checkout`, a plain-file export of the task's code taken at start (a restart
  refreshes it). Nothing runs in or writes to the task's worktree, which the factory may hand to another task
- Consumes the `preview` section of that checkout's `factory.yaml` (the factory core owns the rest of the file),
  `GIGACHAD_PREVIEW_DATABASE_URL` (the development database, on whose server every preview's database is made; unset:
  `GIGACHAD_DATABASE_URL`, with `PGPASSWORD` written into the preview's `{database_url}` as its processes do not
  inherit it) and `GIGACHAD_PREVIEW_URL`, where the browser reaches the preview gate (unset: the machine's tailnet
  address of the gate, without a tailnet its loopback address)
- Provides `start_preview`, `get_preview` and `stop_preview`: the processes of one task on loopback ports
  `PREVIEW_PORTS`, each in its own process group and session, with an empty database and a data directory of their own.
  They get `INHERITED_ENVIRONMENT` plus `POOL_ENVIRONMENT` and the config's `env`, nothing else of the backend's, and
  `FACTORY_SANDBOX_ENV` naming that `env`, so their calls to the real factory pass none of it on to its runners
- Provides the factory's review preview (contract review-preview, run by `factory/preview.sh` as
  `python -m lib.factory_preview review-start|review-stop`): the commit checked out in the working directory, its
  processes plus the section's `review_gate`, a preview gate of its own whose origin is the URL the reviewer opens.
  State key `review-<wave id>`, so it never meets a task's UI preview. A start blocks until it serves and leaves
  nothing behind when it fails
- Placeholders in `argv`, `ready_url`, `env` and `url`: `{port.<process name or extra port>}`, `{repo_path}` (the
  task's primary repository checkout, for its shared packages), `{database_url}` (with `database: true`), `{data_dir}`,
  `{user}` (the login name the backend runs under) and, in a workspace's live preview only, `{worktree_path}`
- `lib.workspace_preview` runs live previews of factory workspaces on this module's internals (section, ports,
  database, processes, state, locks): its state keys start with `live-` and share the state root, locks and port range
- The section's optional `setup` commands run one after the other in the checkout before the processes start (the
  export has no installed packages); each must exit 0 within `SETUP_TIMEOUT_SECONDS`
- State is one directory per task under `$XDG_STATE_HOME/gigachad-bot/factory-previews`: `state.json`, a log per
  process, `setup.log`, `checkout/` and `data/`. Every backend worker reads it and a preview outlives a backend reload,
<<<<<<< e179ade430d622544e4d54d78ef357be50a882e1
  nothing stops it but `stop_preview`, which `lib.preview_cleanup` calls once its task is gone or its review long
  over
- Locks, over all workers: one per preview (`_preview_lock`) for starting, stopping or otherwise changing it, the slow
  work included, so a stop waits for a running start. One shared by all (`_locked`) only for choosing ports and writing
  the state that takes them; nothing slow runs under it. Whoever needs both takes the preview's first
=======
  nothing stops it but `stop_preview`, which `lib.preview_cleanup` calls once its task is gone or the preview is
  overaged. A lock file beside the directories makes starts and stops take turns across workers
>>>>>>> 19d981bcb4e370e7e5a33be0ed2643cee8591995
- A recorded process counts only while `/proc` shows it with the start time and boot it was recorded with, so state
  left by a reboot or a reused pid reads as `failed` and its process group is never signalled (Linux only)
- `through_gate` moves a preview's loopback URL onto the gate (`backend/preview_gate.py`): the browser cannot reach
  the port itself
- `start_preview` and `stop_preview` block on subprocesses and the database, `get_preview` on HTTP requests: call
  them with `asyncio.to_thread`
"""

from collections.abc import Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
import fcntl
import http.client
import os
from pathlib import Path
import pwd
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
from typing import Annotated, Literal, LiteralString
import urllib.error
from urllib.parse import urlsplit
import urllib.request

import psycopg
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict, make_conninfo
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
import yaml

from config import FACTORY_SANDBOX_VARIABLE, state_dir
from lib.addresses import PREVIEW_PORTS, address, tailnet_port
from lib.atomic_write import write_atomically
from lib.db_schema import database_url
from lib.factory_task_code import FactoryTaskRef, TaskCodeUnavailable, export_task_code
from lib.git import GitError, git_text, main_checkout
from lib.machine_settings import MachineFileError, MachineSettingsUnavailable, machine_settings
from lib.ttl_cache import TtlCache

CONFIG_NAME = "factory.yaml"
# Reading the machine's settings runs a subprocess and previews are polled, so one reading, failed or not, serves this long.
MACHINE_GATE_MAX_AGE_SECONDS = 30.0
PREVIEW_DATABASE_VARIABLE = "GIGACHAD_PREVIEW_DATABASE_URL"
LOOPBACK = "127.0.0.1"
# The last two move folders the host shares with its previews: Pi's agent folder and gigachad's state folder.
INHERITED_ENVIRONMENT = ("PATH", "HOME", "USER", "LANG", "PI_CODING_AGENT_DIR", "XDG_STATE_HOME")
# Warm previews share the development server's connections, so each one's pool stays small.
POOL_ENVIRONMENT = {"GIGACHAD_PG_POOL_MIN_SIZE": "1", "GIGACHAD_PG_POOL_MAX_SIZE": "3"}
# Below a preview's data folder: the `factory` command `lib.preview_plans` puts before the real one.
STAND_IN_FOLDER = "factory-stand-in"
READY_REQUEST_TIMEOUT_SECONDS = 2.0
# How long a process group gets to end after SIGTERM, then after SIGKILL.
TERMINATE_WAIT_SECONDS = 5.0
KILL_WAIT_SECONDS = 2.0
LOG_TAIL_BYTES = 1500
SETUP_TIMEOUT_SECONDS = 300
# A PostgreSQL that does not answer must not hold a preview's lock, and its stop and task delete behind it.
DATABASE_CONNECT_TIMEOUT_SECONDS = 10
REVIEW_KEY_PREFIX = "review-"
# A review start gives up this long before the factory kills it (`review_preview.ready_timeout_s`), so its own
# teardown (process groups, database) still finishes and its error reaches the reviewer.
REVIEW_TEARDOWN_SECONDS = 15
REVIEW_POLL_SECONDS = 0.5
_TASK_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9-]*$")
# What harness-bridge appends to the user's agent folder for the private one of an agent session, which holds no
# engine, packages or sessions: a preview started from such a session shares the user's folder instead.
_SESSION_AGENT_FOLDER = re.compile(r"/harness-bridge/launch/[^/]+/agent/?$")
_PLACEHOLDER = re.compile(r"\{(port\.[^{}\s]+|repo_path|worktree_path|database_url|data_dir|user)\}")
# Readiness requests go straight to loopback, whatever proxy the backend's environment names.
_DIRECT = urllib.request.build_opener(urllib.request.ProxyHandler({}))
# The preview processes this worker started, kept only to reap them when they end: their state is on disk.
_children: dict[int, subprocess.Popen] = {}


class PreviewError(RuntimeError):
    """A preview could not be started or stopped, or `factory.yaml` is invalid. The message says why."""


class PreviewNotConfigured(LookupError):
    """The workspace's `factory.yaml` has no `preview` section."""


class ConfigModel(BaseModel):
    """A part of `factory.yaml`. Keys this module does not know are ignored."""

    model_config = ConfigDict(extra="ignore", frozen=True)


Argv = Annotated[list[str], Field(min_length=1)]
PortName = Annotated[str, Field(pattern=r"^[A-Za-z][A-Za-z0-9_]*$")]


class Preview(BaseModel):
    """A task's preview as the browser sees it. `url` is on the preview gate, `error` ends with a log tail."""

    state: Literal["starting", "ready", "failed", "stopped"]
    url: str | None = None
    error: str | None = None


class PreviewProcess(ConfigModel):
    """One process of a preview. Its `name` picks its port (`{port.<name>}`), `ready_url` answers once it serves.

    In an app slot (`lib.app_slots`), `keeps_running` lets it serve one claimant after the other: it reloads changed files
    by itself and holds no data. `restart_on` names the files whose change restarts it even so; unset, any file's does.
    """

    name: PortName
    argv: Argv
    ready_url: str
    keeps_running: bool = False
    restart_on: list[str] | None = None


class LivePreview(ConfigModel):
    """What a workspace's live preview runs instead, in the worktree itself so edits reload.

    - `setup` replaces the section's `setup`, `argv` the argv of the processes it names, `env` the entries it names
    - `database: copy` starts it on a copy of the development database, in which the tables `without_rows` names are
      empty (`lib.database_copy`)
    """

    setup: list[Argv] | None = None
    argv: dict[PortName, Argv] = Field(default_factory=dict)
    env: dict[str, str] = Field(default_factory=dict)
    database: Literal["empty", "copy"] = "empty"
    without_rows: list[str] = []


class SyncRule(ConfigModel):
    """Brings installed packages in line, in place: *run* when a file matching *when* changed."""

    when: Annotated[list[str], Field(min_length=1)]
    run: Argv


class AppVersion(ConfigModel):
    """How an app proves which commit it serves: *file* gets *content* with `{commit}` filled, *url* then answers it."""

    file: str
    content: str
    url: str


class AppConfig(ConfigModel):
    """An app agents can claim (`lib.app_slots`): *processes* of the section under a name, *description* is all they see.

    `argv` replaces the argv of the processes it names, `on_claim` runs for every new claimant after its data is reset.
    """

    description: Annotated[str, Field(min_length=1)]
    processes: Annotated[list[PortName], Field(min_length=1)]
    argv: dict[PortName, Argv] = Field(default_factory=dict)
    sync: list[SyncRule] = []
    on_claim: list[Argv] = []
    version: AppVersion | None = None
    idle_stop_s: Annotated[int, Field(gt=0)] = 1800


AppName = Annotated[str, Field(pattern=r"^[a-z][a-z0-9-]{0,19}$")]


class PreviewConfig(ConfigModel):
    """The `preview` section of `factory.yaml`.

    - `extra_ports` names ports a process listens on besides its own; `review_gate` runs only in a review preview
      and a workspace's live preview
    - `app`: the repository offers a workspace's live preview as the whole window; `live` its variants
    """

    processes: Annotated[list[PreviewProcess], Field(min_length=1)]
    extra_ports: list[PortName] = []
    review_gate: PreviewProcess | None = None
    setup: list[Argv] = []
    env: dict[str, str] = Field(default_factory=dict)
    database: bool = False
    url: str
    ready_timeout_s: Annotated[int, Field(gt=0)] = 180
    app: bool = False
    live: LivePreview = LivePreview()
    apps: dict[AppName, AppConfig] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _unique_port_names(self) -> "PreviewConfig":
        gate = [self.review_gate.name] if self.review_gate else []
        process_names = [process.name for process in self.processes] + gate
        names = process_names + self.extra_ports
        if len(set(names)) != len(names):
            raise ValueError("preview process and port names must be unique")
        unknown = sorted(set(self.live.argv) - set(process_names))
        if unknown:
            raise ValueError(f"live.argv names no preview process: {', '.join(unknown)}")
        for name, app in self.apps.items():
            unknown = sorted((set(app.processes) | set(app.argv)) - set(process_names))
            if unknown:
                raise ValueError(f"apps.{name} names no preview process: {', '.join(unknown)}")
        return self

    @model_validator(mode="after")
    def _live_database_is_consistent(self) -> "PreviewConfig":
        is_copy = self.live.database == "copy"
        if is_copy and not self.database:
            raise ValueError("live.database: copy needs database: true")
        if self.live.without_rows and not is_copy:
            raise ValueError("live.without_rows needs live.database: copy")
        return self

    def live_variant(self) -> "PreviewConfig":
        """This section as a workspace's live preview runs it: `live`'s setup, argv and env in place of those they replace."""

        def live_process(process: PreviewProcess) -> PreviewProcess:
            argv = self.live.argv.get(process.name)
            return process if argv is None else process.model_copy(update={"argv": argv})

        return self.model_copy(update={
            "setup": self.setup if self.live.setup is None else self.live.setup,
            "processes": [live_process(process) for process in self.processes],
            "review_gate": self.review_gate and live_process(self.review_gate),
            "env": {**self.env, **self.live.env},
        })


class ProcessState(BaseModel):
    """A started process. `pid` is also its process group and session, `start_ticks` tells it from a later process
    with the same pid."""

    name: str
    pid: int
    start_ticks: int
    ready_url: str
    log: str


class PreviewState(BaseModel):
    """What `state.json` keeps of a preview.

    - `task_id` is the state key: a task's id for its UI preview, `review-<wave id>` for the wave's review preview
    - `ports` holds every process name and `extra_ports`, `processes` those started so far
    - `review_url` is the URL on the preview's own gate, when it runs one (review and live previews)
    """

    task_id: str
    boot_id: str
    url: str
    started_at: float
    ready_timeout_s: int
    ports: dict[str, int]
    extra_ports: list[str] = []
    database: str | None
    data_dir: str
    processes: list[ProcessState] = []
    review_url: str | None = None


@dataclass(frozen=True)
class MachineSettingsFailure:
    """Why the machine's settings could not be read."""

    reason: str


_machine_gate_url: TtlCache[str | MachineSettingsFailure] = TtlCache(MACHINE_GATE_MAX_AGE_SECONDS)


def preview_gate_url() -> str:
    """Base URL the browser reaches the preview gate at: `GIGACHAD_PREVIEW_URL`, else the machine's address of the gate.

    `PreviewError` when the variable is unset and the machine's settings cannot be read.
    """
    configured_url = os.environ.get("GIGACHAD_PREVIEW_URL")
    if configured_url:
        return configured_url.rstrip("/")
    gate_url = _machine_gate_url.get(_read_machine_gate_url)
    if isinstance(gate_url, MachineSettingsFailure):
        raise PreviewError(gate_url.reason)
    return gate_url


def _read_machine_gate_url() -> str | MachineSettingsFailure:
    """The gate's tailnet address, its loopback address without a tailnet. A failure is answered, so that it is cached too."""
    try:
        machine = machine_settings()
    except (MachineFileError, MachineSettingsUnavailable) as exc:
        return MachineSettingsFailure(str(exc))
    if machine.tailnet is None:
        return address("shared", "previewGate").url
    return f"https://{machine.name}.{machine.tailnet}:{tailnet_port('previewGate')}"


def through_gate(url: str) -> str:
    """Move a preview's loopback URL onto the preview gate, keeping path and query. Any other URL stays as it is."""
    return _moved_onto(url, preview_gate_url())


def _moved_onto(url: str, gate_url: str) -> str:
    parts = urlsplit(url)
    if parts.hostname != LOOPBACK or parts.port not in PREVIEW_PORTS:
        return url
    return f"{gate_url}{url.removeprefix(f'{parts.scheme}://{parts.netloc}')}"


def start_preview(task: FactoryTaskRef) -> Preview:
    """Start the preview of *task* in a fresh export of its code and answer `starting` at once, `get_preview` tells when it serves.

    A preview that already starts or serves is answered as it is, a failed one is torn down and started again.
    `PreviewNotConfigured` without a `preview` section, `PreviewError` when the gate's address, the task's code, a port,
    the database, a setup command or a process fails.
    """
    gate_url = preview_gate_url()  # before anything starts: a failure leaves nothing running
    with _preview_lock(task.id):
        _reap()
        existing = _read_state(task.id)
        if existing is not None:
            preview = _status(existing)
            if preview.state != "failed":
                return preview
            _tear_down(existing)
        state = _launch(task, task.id, is_review=False)
    return Preview(state="starting", url=_moved_onto(state.url, gate_url))


def start_review_preview(task_id: str, worktree: Path) -> str:
    """Start the review preview of the commit *worktree* has checked out, block until it serves, answer its URL.

    - Runs the `preview` section's processes and its `review_gate`; the URL is the section's `url` on that gate
    - A review preview of the task that runs already is replaced: the reviewed commit may have moved
    - Gives up `REVIEW_TEARDOWN_SECONDS` before `review_preview.ready_timeout_s`, else after the section's own timeout
    - `PreviewError` when it fails or is not ready in time, `PreviewNotConfigured` without a `preview` section; nothing
      of it is left then
    """
    key = _review_key(task_id)
    task = _reviewed_commit(task_id, worktree)
    with _preview_lock(key):
        _reap()
        existing = _read_state(key)
        if existing is not None:
            _tear_down(existing)
        state = _launch(task, key, is_review=True)
    while (preview := _review_status(key)).state == "starting":
        time.sleep(REVIEW_POLL_SECONDS)
    if preview.state != "ready":
        stop_preview(key)
        raise PreviewError(preview.error or f"The review preview is {preview.state}")
    assert state.review_url is not None  # a review launch always records it
    return state.review_url


def stop_review_preview(task_id: str) -> None:
    """End the review preview of *task_id* like `stop_preview`; nothing to stop is fine."""
    stop_preview(_review_key(task_id))


def _review_status(key: str) -> Preview:
    """The review preview's status with its loopback URL: it has a gate of its own and never needs the shared one's address."""
    _reap()
    state = _read_state(key)
    if state is None:
        raise PreviewError("The review preview was stopped while it started")
    return _loopback_status(state)


def _review_key(task_id: str) -> str:
    """The state key of the task's review preview; it names a directory and a database, so the id is checked."""
    if not _TASK_ID.match(task_id):
        raise PreviewError(f"A task id holds only letters, digits and dashes, got {task_id!r}")
    return f"{REVIEW_KEY_PREFIX}{task_id}"


def _reviewed_commit(task_id: str, worktree: Path) -> FactoryTaskRef:
    """The task as the commit *worktree* has checked out: `export_task_code` exports a `merged` commit as it is."""
    repo = main_checkout(worktree)
    if repo is None:
        raise PreviewError(f"{worktree} is not in a git work tree")
    try:
        commit = git_text(worktree, "rev-parse", "HEAD").strip()
    except GitError as exc:
        raise PreviewError(f"The reviewed commit of {worktree} is unknown: {exc}") from exc
    return FactoryTaskRef(id=task_id, repo=str(repo), branch="", target=None, merged=commit)


def _launch(task: FactoryTaskRef, key: str, is_review: bool) -> PreviewState:
    """Export *task*'s code and start its preview under state key *key*. Hold its lock; a failure leaves nothing."""
    directory = _task_directory(key)
    checkout = directory / "checkout"
    config = _exported_config(task, checkout, is_review)
    paths = {"repo_path": task.repo}
    try:
        with _locked():
            state = _new_state(key, config, paths, with_review_gate=is_review)
            _write_state(state)
        if state.database is not None:
            _create_empty_database(state.database)
    except Exception:
        shutil.rmtree(directory, ignore_errors=True)  # only the export and the ports' record so far
        raise
    try:
        _start_processes(state, config, checkout, paths, with_review_gate=is_review)
    except PreviewError:
        _tear_down(state)
        raise
    return state


def _preview_processes(config: PreviewConfig, with_review_gate: bool) -> list[PreviewProcess]:
    gate = [config.review_gate] if with_review_gate and config.review_gate else []
    return config.processes + gate


def _new_state(key: str, config: PreviewConfig, paths: dict[str, str], with_review_gate: bool) -> PreviewState:
    """The record of a preview under *key* that runs nothing yet: its ports taken, its URLs filled, its database
    named but not made. Hold `_locked` until the state is written: only a written state holds its ports.

    *paths* are the path placeholders (`repo_path`, `worktree_path`) and their values.
    """
    processes = _preview_processes(config, with_review_gate)
    ports = _allocate_ports([process.name for process in processes] + config.extra_ports)
    database = f"gigachad_preview_{key}" if config.database else None
    state = PreviewState(
        task_id=key, boot_id=_boot_id(), url=config.url, started_at=time.time(), ready_timeout_s=config.ready_timeout_s,
        ports=ports, extra_ports=config.extra_ports, database=database, data_dir=str(_task_directory(key) / "data"),
    )
    state.url = _filled(config.url, _placeholder_values(state, paths))
    if with_review_gate and config.review_gate:
        state.review_url = _moved_onto(state.url, f"http://{LOOPBACK}:{ports[config.review_gate.name]}")
    return state


def _create_empty_database(database: str) -> None:
    """Make *database*, replacing one a crashed start left."""
    _admin(database, "created", "DROP DATABASE IF EXISTS {} WITH (FORCE)", "CREATE DATABASE {}")


def _drop_database(database: str) -> None:
    _admin(database, "dropped", "DROP DATABASE IF EXISTS {} WITH (FORCE)")


def _placeholder_values(state: PreviewState, paths: dict[str, str]) -> dict[str, str]:
    values = {**paths, "data_dir": state.data_dir, "user": pwd.getpwuid(os.geteuid()).pw_name}
    values.update({f"port.{name}": str(port) for name, port in state.ports.items()})
    if state.database is not None:
        values["database_url"] = _preview_database_url(state.database)
    return values


def _process_environment(config: PreviewConfig, values: dict[str, str]) -> dict[str, str]:
    """All a preview's process gets: few inherited variables, a small pool and the section's `env`, its names marked as sandboxed.

    `STAND_IN_FOLDER` comes first on PATH: only a preview fed with the owner's plans has it (`lib.preview_plans`).
    """
    environment = {name: os.environ[name] for name in INHERITED_ENVIRONMENT if name in os.environ}
    if "PI_CODING_AGENT_DIR" in environment:
        environment["PI_CODING_AGENT_DIR"] = _SESSION_AGENT_FOLDER.sub("", environment["PI_CODING_AGENT_DIR"])
    environment["PATH"] = os.pathsep.join([f"{values['data_dir']}/{STAND_IN_FOLDER}", environment.get("PATH", os.defpath)])
    environment.update(POOL_ENVIRONMENT)
    environment.update({name: _filled(value, values) for name, value in config.env.items()})
    environment[FACTORY_SANDBOX_VARIABLE] = ",".join(config.env)
    return environment


def _start_processes(
    state: PreviewState, config: PreviewConfig, workdir: Path, paths: dict[str, str], with_review_gate: bool,
) -> None:
    """Run *config*'s setup in *workdir*, then start its processes there, each recorded in *state* as it starts.

    `PreviewError` when a step fails; what started by then keeps running for the caller to end.
    """
    values = _placeholder_values(state, paths)
    environment = _process_environment(config, values)
    setup_commands = [[_filled(argument, values) for argument in argv] for argv in config.setup]
    commands = [
        (process.name, [_filled(argument, values) for argument in process.argv], _filled(process.ready_url, values))
        for process in _preview_processes(config, with_review_gate)
    ]
    directory = _task_directory(state.task_id)
    try:
        Path(state.data_dir).mkdir(parents=True, exist_ok=True)
        _write_state(state)
        _run_setup(setup_commands, workdir, environment, directory / "setup.log")
        for name, argv, ready_url in commands:
            state.processes.append(_spawn(name, argv, ready_url, workdir, environment, directory / f"{name}.log"))
            _write_state(state)
    except OSError as exc:
        raise PreviewError(f"The preview did not start: {exc}") from exc


def get_preview(task_id: str) -> Preview | None:
    """The preview of *task_id*, None when none was started or it was stopped.

    `ready` once every `ready_url` answers, `failed` when a process no longer runs or `ready_timeout_s` passed
    without all of them answering, else `starting`. A failed preview keeps its logs and ports until it is stopped
    or started again.
    """
    _reap()
    state = _read_state(task_id)
    return None if state is None else _status(state)


def stop_preview(task_id: str) -> None:
    """End the preview of *task_id*: its process groups (SIGTERM, then SIGKILL), its database, its directory.

    Nothing to stop is fine. `PreviewError` when the database cannot be dropped: the state stays for another try.
    """
    with _preview_lock(task_id):
        _reap()
        state = _read_state(task_id)
        if state is not None:
            _tear_down(state)


def _exported_config(task: FactoryTaskRef, checkout: Path, is_review: bool) -> PreviewConfig:
    """Export the task's code to *checkout* and read its preview section. On failure nothing of the task is left."""
    shutil.rmtree(checkout.parent, ignore_errors=True)  # a start that died before writing its state
    try:
        export_task_code(task, checkout)
        config = _preview_config(checkout)
        return _review_config(checkout, config) if is_review else config
    except (TaskCodeUnavailable, GitError) as exc:
        shutil.rmtree(checkout.parent, ignore_errors=True)
        raise PreviewError(f"The task's code could not be exported: {exc}") from exc
    except (PreviewError, PreviewNotConfigured):
        shutil.rmtree(checkout.parent, ignore_errors=True)
        raise


def preview_server_url() -> str:
    """The development database: its server holds every preview's database. The backend's own database when
    `GIGACHAD_PREVIEW_DATABASE_URL` is unset."""
    return os.environ.get(PREVIEW_DATABASE_VARIABLE) or database_url()


def _preview_database_url(database: str) -> str:
    """The preview server's connection with *database* as its name.

    On the backend's own server its libpq password (`PGPASSWORD`, as the development launchers set it) is written in,
    because the preview's processes do not inherit the backend's environment. Another server never gets that password.
    """
    server_url = preview_server_url()
    password = os.environ.get("PGPASSWORD")
    is_backends_server = not os.environ.get(PREVIEW_DATABASE_VARIABLE)
    has_own_password = "password" in conninfo_to_dict(server_url)
    needs_backends_password = is_backends_server and not has_own_password
    inherited_password = {"password": password} if password and needs_backends_password else {}
    return make_conninfo(server_url, dbname=database, **inherited_password)


def _run_setup(commands: list[list[str]], checkout: Path, environment: dict[str, str], log: Path) -> None:
    """Run the setup *commands* in turn in *checkout*, output to *log*. `PreviewError` with the log tail on a failure."""
    with log.open("ab") as output:
        for argv in commands:
            try:
                completed = subprocess.run(
                    argv, cwd=checkout, env=environment, stdin=subprocess.DEVNULL, stdout=output,
                    stderr=subprocess.STDOUT, timeout=SETUP_TIMEOUT_SECONDS, check=False,
                )
            except subprocess.TimeoutExpired:
                output.flush()
                raise PreviewError(f"The preview setup {argv[0]} took over {SETUP_TIMEOUT_SECONDS} s{_log_tail(str(log))}") from None
            if completed.returncode != 0:
                output.flush()
                raise PreviewError(f"The preview setup {argv[0]} exited with {completed.returncode}{_log_tail(str(log))}")


def _preview_config(workspace: Path) -> PreviewConfig:
    """The `preview` section of the workspace's `factory.yaml`, placeholders as written."""
    file = workspace / CONFIG_NAME
    section = _factory_document(file).get("preview")
    if not section:
        raise PreviewNotConfigured(f"{file} has no preview section")
    try:
        return PreviewConfig.model_validate(section)
    except ValidationError as exc:
        raise PreviewError(f"The preview section of {file} is invalid: {exc}") from exc


def _review_config(workspace: Path, config: PreviewConfig) -> PreviewConfig:
    """*config* as a review preview runs it: it needs a `review_gate`, and waits only as long as the factory lets it."""
    file = workspace / CONFIG_NAME
    if config.review_gate is None:
        raise PreviewError(f"The preview section of {file} has no review_gate, which a review preview needs")
    review_section = _factory_document(file).get("review_preview")
    factory_timeout_seconds = review_section.get("ready_timeout_s") if isinstance(review_section, dict) else None
    if not isinstance(factory_timeout_seconds, int):
        return config
    ready_timeout_seconds = max(1, factory_timeout_seconds - REVIEW_TEARDOWN_SECONDS)
    return config.model_copy(update={"ready_timeout_s": ready_timeout_seconds})


def _factory_document(file: Path) -> dict:
    """The parsed `factory.yaml` *file*, empty when there is none."""
    try:
        document = yaml.safe_load(file.read_text(encoding="utf-8")) or {}
    except FileNotFoundError:
        return {}
    except yaml.YAMLError as exc:
        raise PreviewError(f"{file} is invalid: {exc}") from exc
    if not isinstance(document, dict):
        raise PreviewError(f"{file} is invalid: it is not a mapping")
    return document


def _state_root() -> Path:
    return state_dir() / "factory-previews"


def _task_directory(task_id: str) -> Path:
    return _state_root() / task_id


@contextmanager
def _locked() -> Iterator[None]:
    """Hold the lock all previews share, so no two take the same port. Nothing slow runs under it."""
    root = _state_root()
    root.mkdir(parents=True, exist_ok=True)
    with (root / "lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


@contextmanager
def _preview_lock(key: str) -> Iterator[None]:
    """Hold the preview *key* alone. Never take it while holding `_locked` or another preview's."""
    folder = state_dir() / "factory-preview-locks"  # apart from the state root, whose directories are the previews
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / f"{key}.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _read_state(task_id: str) -> PreviewState | None:
    try:
        return PreviewState.model_validate_json((_task_directory(task_id) / "state.json").read_text())
    except FileNotFoundError:
        return None


def _readable_state(task_id: str) -> PreviewState | None:
    """The task's state, None when it cannot be read: one bad file must not block every other preview's start."""
    try:
        return _read_state(task_id)
    except (OSError, ValueError):  # pydantic's ValidationError is a ValueError
        return None


def _write_state(state: PreviewState) -> None:
    """Replace the task's `state.json` in one step: a reader never sees half a file."""
    file = _task_directory(state.task_id) / "state.json"
    write_atomically(file, state.model_dump_json().encode())


def _filled(template: str, values: dict[str, str]) -> str:
    def value(match: re.Match[str]) -> str:
        if match[1] not in values:
            raise PreviewError(f"The preview uses {{{match[1]}}}, which has no value: a process name or `database: true` is missing")
        return values[match[1]]

    return _PLACEHOLDER.sub(value, template)


def _allocate_ports(names: list[str]) -> dict[str, int]:
    """A free port of `PREVIEW_PORTS` per name: one no recorded preview holds and nothing listens on."""
    root = _state_root()
    states = [_readable_state(entry.name) for entry in root.iterdir() if entry.is_dir()]
    taken = {port for state in states if state is not None for port in state.ports.values()}
    ports: dict[str, int] = {}
    for name in names:
        port = next((port for port in PREVIEW_PORTS if port not in taken and _is_bindable(port)), None)
        if port is None:
            raise PreviewError(f"No free preview port for {name} in {PREVIEW_PORTS.start}-{PREVIEW_PORTS.stop - 1}")
        taken.add(port)
        ports[name] = port
    return ports


def _is_bindable(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind((LOOPBACK, port))
        except OSError:
            return False
    return True


def _admin(name: str, verb: str, *statements: LiteralString) -> None:
    """Run *statements*, each naming database *name*, on the previews' server; *verb* says what failed."""
    try:
        with psycopg.connect(
            preview_server_url(), autocommit=True, connect_timeout=DATABASE_CONNECT_TIMEOUT_SECONDS,
        ) as connection:
            for statement in statements:
                connection.execute(sql.SQL(statement).format(sql.Identifier(name)))
    except psycopg.Error as exc:
        raise PreviewError(f"The preview database {name} could not be {verb}: {exc}") from exc


def _spawn(name: str, argv: list[str], ready_url: str, workspace: Path, environment: dict[str, str], log: Path) -> ProcessState:
    """Start *argv* in *workspace* as the leader of a new session, its output going to *log*."""
    with log.open("wb") as output:
        process = subprocess.Popen(
            argv, cwd=workspace, env=environment, stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    # Not reaped yet, so `/proc` still has it even if it ended already.
    _, _, start_ticks = _process_stat(process.pid)
    _children[process.pid] = process
    return ProcessState(name=name, pid=process.pid, start_ticks=start_ticks, ready_url=ready_url, log=str(log))


def _reap() -> None:
    """Collect the ended processes this worker started, so they do not stay behind as zombies."""
    for pid, process in list(_children.items()):
        if process.poll() is not None:
            del _children[pid]


def _boot_id() -> str:
    return Path("/proc/sys/kernel/random/boot_id").read_text().strip()


def _process_stat(pid: int) -> tuple[str, int, int] | None:
    """State letter, process group and start time (clock ticks since boot) of *pid*, None when there is no such process."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return None
    # The fields after the command name, which may itself hold spaces and brackets: state is field 3 of `proc(5)`.
    fields = stat[stat.rindex(")") + 2 :].split()
    return fields[0], int(fields[2]), int(fields[19])


def _runs(state: PreviewState, process: ProcessState) -> bool:
    """Whether the recorded *process* itself still runs: same boot, same start time, not a zombie."""
    stat = _process_stat(process.pid)
    return state.boot_id == _boot_id() and stat is not None and stat[0] != "Z" and stat[2] == process.start_ticks


def _own_groups(state: PreviewState) -> list[int]:
    """The process groups of *state* that may be signalled.

    None from another boot, and none whose pid now belongs to a later process. A leader that is gone leaves its
    group to what it started (`npm exec` and the server under it): the kernel keeps that id from new processes.
    """
    if state.boot_id != _boot_id():
        return []
    groups = []
    for process in state.processes:
        stat = _process_stat(process.pid)
        if stat is None or stat[2] == process.start_ticks:
            groups.append(process.pid)
    return groups


def _running_groups() -> set[int]:
    """The process groups with a process that still runs, zombies not counted."""
    stats = [_process_stat(int(entry)) for entry in os.listdir("/proc") if entry.isdigit()]
    return {stat[1] for stat in stats if stat is not None and stat[0] != "Z"}


def _signal_groups(groups: list[int], signal_number: signal.Signals) -> None:
    for group in groups:
        with suppress(ProcessLookupError):
            os.killpg(group, signal_number)


def _wait_until_gone(groups: list[int], seconds: float) -> bool:
    deadline = time.monotonic() + seconds
    while True:
        _reap()
        if _running_groups().isdisjoint(groups):
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.05)


def _end_processes(state: PreviewState) -> None:
    """End the process groups of *state*: SIGTERM, then SIGKILL to what is left."""
    groups = _own_groups(state)
    _signal_groups(groups, signal.SIGTERM)
    if not _wait_until_gone(groups, TERMINATE_WAIT_SECONDS):
        _signal_groups(groups, signal.SIGKILL)
        _wait_until_gone(groups, KILL_WAIT_SECONDS)


def _tear_down(state: PreviewState) -> None:
    """End the processes of *state*, drop its database, then remove its directory and with it the state."""
    _end_processes(state)
    if state.database is not None:
        _drop_database(state.database)
    shutil.rmtree(_task_directory(state.task_id), ignore_errors=True)


def _responds(url: str) -> bool:
    try:
        with _DIRECT.open(url, timeout=READY_REQUEST_TIMEOUT_SECONDS) as response:
            return response.status < 500
    except urllib.error.HTTPError as exc:
        return exc.code < 500
    except (urllib.error.URLError, http.client.HTTPException, OSError, ValueError):
        return False


def _log_tail(log: str) -> str:
    """The end of the log file *log* as a suffix for an error message, empty without output."""
    try:
        with Path(log).open("rb") as file:
            file.seek(0, os.SEEK_END)
            file.seek(max(0, file.tell() - LOG_TAIL_BYTES))
            tail = file.read().decode(errors="replace").strip()
    except OSError:
        return ""
    return f":\n{tail}" if tail else ""


def _ended_process(state: PreviewState) -> ProcessState | None:
    """The first recorded process of *state* that no longer runs."""
    return next((process for process in state.processes if not _runs(state, process)), None)


def _ended_error(process: ProcessState) -> str:
    return f"The preview process {process.name} is not running{_log_tail(process.log)}"


def _status(state: PreviewState) -> Preview:
    """The preview as the browser sees it, its URL on the preview gate."""
    preview = _loopback_status(state)
    if preview.url is None:
        return preview
    return preview.model_copy(update={"url": through_gate(preview.url)})


def _loopback_status(state: PreviewState) -> Preview:
    ended = _ended_process(state)
    if ended is not None:
        return Preview(state="failed", error=_ended_error(ended))
    started = {process.name for process in state.processes}
    # A name without a process: another worker is between two spawns, or died there.
    pending = [name for name in state.ports if name not in started and name not in state.extra_ports]
    silent = [process for process in state.processes if not _responds(process.ready_url)]
    pending += [process.name for process in silent]
    if not pending:
        return Preview(state="ready", url=state.url)
    if time.time() - state.started_at > state.ready_timeout_s:
        log_tail = _log_tail(silent[0].log) if silent else ""
        error = f"The preview was not ready after {state.ready_timeout_s} s: {', '.join(pending)}{log_tail}"
        return Preview(state="failed", error=error)
    return Preview(state="starting", url=state.url)


def _main(arguments: list[str]) -> int:
    """`review-start` or `review-stop` the review preview keyed `review-<wave id>`, `FACTORY_TASK_ID` holding the wave's
    id, the reviewed commit checked out in the working directory. A start prints the URL as its only stdout line;
    errors go to stderr with exit 1."""
    task_id = os.environ.get("FACTORY_TASK_ID", "")
    if arguments not in (["review-start"], ["review-stop"]) or not task_id:
        print("usage: FACTORY_TASK_ID=<wave id> python -m lib.factory_preview review-start|review-stop", file=sys.stderr)
        return 2
    try:
        if arguments == ["review-stop"]:
            stop_review_preview(task_id)
        else:
            print(start_review_preview(task_id, Path.cwd()), flush=True)
    except (PreviewError, PreviewNotConfigured) as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
