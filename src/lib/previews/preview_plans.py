"""Feed a running preview with the owner's present plans, so that the plan graph is judged in the real app.

- Run as `factory/preview.sh plans <preview url>`; `factory/preview.sh start` feeds the review preview the same way
- Invariant: nothing a fed preview does changes the owner's stores, repositories, wave homes or running agents. Reads go
  to the owner's factory data; every write lands in a copy or is refused
- The factory that runs is that of the checkout that feeds (`FACTORY_CLI`), not the installed release, so that a change
  of its answers and the views reading them are judged together
- The copy: the brainstorm's logs and, of the plan stores its plans name, `plan.jsonl` and each wave's `wave.jsonl`, in
  the preview's own `MEMORY_STORE_ROOT`. Recorded repository paths become throwaway repositories of the same name (a
  store is named after its repository's folder) without a `factory.yaml`, for which the factory refuses to start a plan
- The factory takes a plan store's wave only when `<factory home>/waves/<id>` leads to the home in that store: the read
  factory home has a `waves/` of its own whose links lead to the copied homes, the other entries to the owner's
- Live: tasks, running processes and what a wave's home holds beside its log (linked). A copy's state: each wave's log,
  so a wave's own progress since the feeding is not shown, nor is a wave declared since
- The copied records belong to no session: a thread of the preview may then change them, as their own sessions may
- A repository that is gone stays gone in the copy: its plans read as stuck there as well
- `factory/preview_factory.py` stands in for the `factory` command: `lib.previews.preview_runtime` puts `STAND_IN_FOLDER` first on
  every preview's PATH, and it exists in a fed preview alone
- `factory/preview_sample_plan.py` shows a claimed app a made-up plan through the same folders and stand-in
  (`FedFolders`, `install_stand_in`), so that a feeding replaces it like an earlier feeding
- Feeding ends with a harmless changing call through the preview's backend. Unless the stand-in refuses it, all that was
  fed is removed. genai-host offers no such call: that it finds the stand-in is read from its process environment
- Feeding again replaces the copy, changes made to it included
"""

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import urllib.error
import urllib.request

import yaml

from config import memory_store_root
from lib.foundation.git import main_checkout, run_git
from lib.previews.preview_runtime import (
    DIRECT_OPENER,
    LOOPBACK,
    STAND_IN_FOLDER,
    PreviewError,
    PreviewState,
    read_state_if_readable,
    state_root,
    still_runs,
)

CHECKOUT = Path(__file__).resolve().parents[3]
STAND_IN = CHECKOUT / "factory" / "preview_factory.py"
FACTORY_CLI = CHECKOUT / "packages" / "agent-factory" / "src" / "cli.ts"
STAND_IN_CONFIG = "stand_in.json"
FED_FOLDER = "plans"
# What the stand-in runs on the copy instead of refusing it.
COPY_ACTIONS = ("brainstorm.call", "brainstorm.open", "workspaces.open")
# The processes of the `preview` section that call the factory.
BACKEND = "backend"
FACTORY_CALLERS = (BACKEND, "genai_host")
BACKEND_TIMEOUT_SECONDS = 30.0
_PREVIEW_PORT = re.compile(r"/preview/(\d+)")


@dataclass(frozen=True)
class PlanSource:
    """Whose plans are shown: a repository's brainstorm in *stores*, read by the factory's CLI *command* from *agent_dir*."""

    repository: Path
    stores: Path
    agent_dir: Path
    command: list[str]


@dataclass(frozen=True)
class FedFolders:
    """Where a preview with the data folder *data_dir* and the memory stores *stores* keeps what it is fed."""

    data_dir: Path
    stores: Path

    @property
    def root(self) -> Path:
        return self.data_dir / FED_FOLDER

    @property
    def repositories(self) -> Path:
        return self.root / "repositories"

    @property
    def read_agent_dir(self) -> Path:
        """The agent folder the stand-in reads the factory from."""
        return self.root / "read-agent"

    @property
    def stand_in(self) -> Path:
        return self.data_dir / STAND_IN_FOLDER / "factory"

    @property
    def copy_agent_dir(self) -> Path:
        """The agent folder the stand-in changes the brainstorm from: its factory knows no repository, wave or task."""
        return self.root / "copy-agent"

    def copy_of(self, repository: str) -> Path:
        """The throwaway repository in place of the recorded path *repository*."""
        return self.repositories / Path(repository).name


@dataclass(frozen=True)
class StandInScope:
    """What a stand-in shows and lets a preview change.

    Attributes
    ----------
    fed_stores : list[str]
        Memory stores of the shown plans, which `remove_fed_data` removes.
    changeable_repositories : Path
        The brainstorms of the repositories below it can be changed.
    workspace_folders : Path
        A thread can start in a folder below it: the stand-in answers that the repository is not registered.
    thread_folder : Path
        The repository whose plans are shown.
    copy_actions : tuple[str, ...]
        Actions that run with the factory home that knows no repository.
    allows_approval : bool
        A plan can be approved: only where the repositories have no `factory.yaml`, for which the factory refuses its start.
    notice : str
        Why every other change is refused, as the user reads it.
    """

    fed_stores: list[str]
    changeable_repositories: Path
    workspace_folders: Path
    thread_folder: Path
    notice: str
    copy_actions: tuple[str, ...] = COPY_ACTIONS
    allows_approval: bool = True


def feed_preview(preview_url: str, repository: Path) -> str:
    """Feed the preview at *preview_url* with the plans of *repository*'s brainstorm; what was fed, for a person to read.

    `PreviewError` when no fed state could be reached that keeps the owner's data safe; nothing fed is left then.
    """
    state = _preview_at(preview_url)
    environment = _factory_caller_environment(state)
    folders = FedFolders(Path(state.data_dir), Path(environment["MEMORY_STORE_ROOT"]))
    if not folders.stores.is_relative_to(folders.data_dir):
        raise PreviewError(f"The preview's memory store {folders.stores} is not its own")
    source = _plan_source(repository, environment)
    try:
        plan_count = write_fed_data(source, folders)
        thread_folder = folders.copy_of(str(repository))
        _require_stand_in_answers(state, thread_folder)
        _offer_in_folder_picker(state, thread_folder)
    except BaseException:
        remove_fed_data(folders)
        raise
    return f"{plan_count} plans of {repository} are in the preview. Start a thread in {thread_folder} to see them."


def write_fed_data(source: PlanSource, folders: FedFolders) -> int:
    """Put the stand-in in place, then the copy of *source*'s plans; the number of plans copied."""
    brainstorm = f"{source.repository.name}/brainstorm"
    plan_log = source.stores / brainstorm / "run" / "plan.jsonl"
    if not plan_log.exists():
        raise PreviewError(f"{source.repository} has no brainstorm with plans in {source.stores}")
    plan_changes = [json.loads(line) for line in plan_log.read_text().splitlines()]
    plan_stores = {store for change in plan_changes for store in change.get("data", {}).get("factory_plans", [])}

    thread_folder = folders.copy_of(str(source.repository))
    scope = StandInScope(
        fed_stores=[brainstorm, *sorted(plan_stores)],
        changeable_repositories=folders.repositories,
        workspace_folders=folders.repositories,
        thread_folder=thread_folder,
        notice=f"this is a preview with the owner's real plans, only the brainstorm's copy in {thread_folder} can be changed",
    )
    remove_fed_data(folders)
    install_stand_in(source.command, folders, scope)
    _link_factory_home(source.agent_dir / "factory", folders.read_agent_dir / "factory")
    _create_repository(thread_folder)
    _copy_brainstorm(source.stores / brainstorm, folders.stores / brainstorm, folders)
    copied_homes: dict[Path, Path] = {}
    for store in plan_stores:
        copied_homes |= _copy_plan_store(source.stores / store, folders.stores / store, folders)
    _link_waves(source.agent_dir / "factory" / "waves", folders.read_agent_dir / "factory" / "waves", copied_homes)
    purged_ids = {change["id"] for change in plan_changes if change["op"] == "purge"}
    return len({change["id"] for change in plan_changes} - purged_ids)


def remove_fed_data(folders: FedFolders) -> None:
    """Remove all a feeding wrote, the stand-in last: while fed data is there, it guards it."""
    config = folders.root / STAND_IN_CONFIG
    fed_stores = json.loads(config.read_text())["fed_stores"] if config.exists() else []
    for store in fed_stores:
        shutil.rmtree(folders.stores / store, ignore_errors=True)
    shutil.rmtree(folders.stand_in.parent, ignore_errors=True)
    shutil.rmtree(folders.root, ignore_errors=True)


def _preview_at(url: str) -> PreviewState:
    """The running preview whose frontend *url* names, on whatever gate."""
    match = _PREVIEW_PORT.search(url)
    if match is None:
        raise PreviewError(f"{url} is no preview's URL: it holds no /preview/<port>")
    port = int(match[1])
    states = [read_state_if_readable(entry.name) for entry in state_root().iterdir() if entry.is_dir()]
    for state in states:
        if state is not None and port in state.ports.values() and all(still_runs(state, process) for process in state.processes):
            return state
    raise PreviewError(f"No running preview serves {url}")


def _factory_caller_environment(state: PreviewState) -> dict[str, str]:
    """The backend's environment, once every process that calls the factory is known to find the stand-in."""
    folder = str(Path(state.data_dir) / STAND_IN_FOLDER)
    environments = {process.name: _environment_of(process.pid) for process in state.processes if process.name in FACTORY_CALLERS}
    for name in FACTORY_CALLERS:
        environment = environments.get(name)
        if environment is None:
            raise PreviewError(f"The preview runs no {name}")
        if environment.get("AGENT_FACTORY_CLI"):
            raise PreviewError(f"The preview's {name} names a factory command of its own (AGENT_FACTORY_CLI)")
        if environment["PATH"].split(os.pathsep)[0] != folder:
            raise PreviewError(f"The preview's {name} was started by an older version, which cannot be fed: start it again")
    return environments[BACKEND]


def _environment_of(pid: int) -> dict[str, str]:
    entries = Path(f"/proc/{pid}/environ").read_bytes().decode(errors="replace").split("\0")
    return dict(entry.split("=", 1) for entry in entries if "=" in entry)


def _plan_source(repository: Path, environment: dict[str, str]) -> PlanSource:
    """The owner's plans, read by this checkout's factory with the bun of the preview's processes."""
    agent_dir = environment.get("PI_CODING_AGENT_DIR") or Path(environment["HOME"], ".pi", "agent")
    command = [bun_program(environment["PATH"]), str(FACTORY_CLI)]
    return PlanSource(repository=repository, stores=memory_store_root(), agent_dir=Path(agent_dir), command=command)


def bun_program(path: str) -> str:
    """The bun program itself on *path*: a version manager's shim needs a PATH the stand-in does not give."""
    bun = shutil.which("bun", path=path)
    if bun is None:
        raise PreviewError("The preview's PATH holds no bun to run the factory command")
    return subprocess.run([bun, "-p", "process.execPath"], capture_output=True, text=True, check=True).stdout.strip()


def install_stand_in(command: list[str], folders: FedFolders, scope: StandInScope) -> None:
    """Write the stand-in for the factory's CLI *command*, its two factory homes, what it runs with, and last the command itself."""
    git_only = folders.root / "git-only"
    git = shutil.which("git")
    if git is None:
        raise PreviewError("git is not on PATH")
    git_only.mkdir(parents=True)
    (git_only / "git").symlink_to(git)
    read_home = folders.read_agent_dir / "factory"
    session_marks = folders.copy_agent_dir / "factory" / "brainstorm-sessions"
    read_home.mkdir(parents=True)
    session_marks.mkdir(parents=True)
    (read_home / session_marks.name).symlink_to(session_marks)

    script = folders.root / STAND_IN.name
    shutil.copyfile(STAND_IN, script)
    config = {
        "command": command,
        "read_agent_dir": str(folders.read_agent_dir),
        "copy_agent_dir": str(folders.copy_agent_dir),
        "stores_root": str(folders.stores),
        "repositories": str(scope.changeable_repositories),
        "workspace_folders": str(scope.workspace_folders),
        "thread_folder": str(scope.thread_folder),
        "copy_actions": scope.copy_actions,
        "allows_approval": scope.allows_approval,
        "notice": scope.notice,
        "git_only_path": str(git_only),
        "fed_stores": scope.fed_stores,
    }
    (folders.root / STAND_IN_CONFIG).write_text(json.dumps(config, indent=2))
    folders.stand_in.parent.mkdir()
    folders.stand_in.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{script}" "$@"\n')
    folders.stand_in.chmod(0o755)


def _link_factory_home(real: Path, read_home: Path) -> None:
    """Fill *read_home* with links to the *real* one's entries, its files and summary cache copied."""
    for entry in real.iterdir():
        target = read_home / entry.name
        if entry.name == "cache":
            subprocess.run(["cp", "-a", "--reflink=auto", str(entry), str(target)], check=True)
        elif entry.name == "agents.yaml":
            target.write_text(_agents_without_engine(entry))
        elif entry.name in ("brainstorm-sessions", "waves"):
            continue
        elif entry.is_dir():
            target.symlink_to(entry)
        elif entry.is_file():
            shutil.copyfile(entry, target)


def _agents_without_engine(file: Path) -> str:
    """The factory's agent configuration without its engine: a read from another agent folder would start a second one."""
    configuration = yaml.safe_load(file.read_text()) or {}
    configuration.pop("engine", None)
    return yaml.safe_dump(configuration)


def _copy_brainstorm(source: Path, target: Path, folders: FedFolders) -> None:
    (target / "run").mkdir(parents=True)
    for log in (source / "run").glob("*.jsonl"):
        changes = [json.loads(line) for line in log.read_text().splitlines()]
        for change in changes:
            data = change.get("data", {})
            data.pop("sessions", None)
            if data.get("repo"):
                data["repo"] = _moved_repository(data["repo"], folders)
        _write_lines(target / "run" / log.name, changes)


def _link_waves(real: Path, read: Path, copied_homes: dict[Path, Path]) -> None:
    """The *read* home's `waves/`: links to the *real* one's entries, a wave of *copied_homes* to its copy instead."""
    read.mkdir()
    for entry in real.iterdir():
        target = read / entry.name
        if entry.name == "index":  # reading a wave adds to its caches
            subprocess.run(["cp", "-a", "--reflink=auto", str(entry), str(target)], check=True)
        else:
            target.symlink_to(copied_homes.get(entry.resolve(), entry))


def _copy_plan_store(source: Path, target: Path, folders: FedFolders) -> dict[Path, Path]:
    """Copy a plan store's log and its waves' logs; each wave's home, resolved, with the home of its copy.

    A store its plan claims but that was never made has none.
    """
    plan_log = source / "run" / "plan.jsonl"
    if not plan_log.exists():
        return {}
    events = [json.loads(line) for line in plan_log.read_text().splitlines()]
    declared = events[0]["data"]
    declared["repo"] = _moved_repository(declared["repo"], folders)
    declared["brainstormRepo"] = _moved_repository(declared["brainstormRepo"], folders)
    declared["worktree"] = str(folders.root / "worktrees" / Path(declared["worktree"]).name)
    (target / "run").mkdir(parents=True)
    _write_lines(target / "run" / "plan.jsonl", events)

    copied_homes = {}
    for home, subfolders, files in os.walk(source / "run" / "waves"):
        if "wave.jsonl" not in files:
            continue
        subfolders.clear()
        copy = target / Path(home).relative_to(source)
        _copy_wave_home(Path(home), copy, folders)
        copied_homes[Path(home).resolve()] = copy
    return copied_homes


def _copy_wave_home(home: Path, copy: Path, folders: FedFolders) -> None:
    """Copy a wave's log; link what else its home holds, but for the log's kept fold and the sessions.

    Sessions are recorded by their own paths, which lead to the owner's home.
    """
    declaration_line, *event_lines = (home / "wave.jsonl").read_text().splitlines(keepends=True)
    declaration = json.loads(declaration_line)
    declaration["data"]["repo"] = _moved_repository(declaration["data"]["repo"], folders)
    copy.mkdir(parents=True)
    (copy / "wave.jsonl").write_text(json.dumps(declaration) + "\n" + "".join(event_lines))
    for entry in home.iterdir():
        if not entry.name.startswith("wave.") and entry.name != "sessions":
            (copy / entry.name).symlink_to(entry)


def _moved_repository(recorded: str, folders: FedFolders) -> str:
    """The throwaway repository in place of *recorded*, made when *recorded* itself still exists."""
    copy = folders.copy_of(recorded)
    if Path(recorded).is_dir():
        _create_repository(copy)
    return str(copy)


def _create_repository(folder: Path) -> None:
    if folder.exists():
        return
    folder.mkdir(parents=True)
    run_git(folder, "init", "--quiet", "--initial-branch=main")
    author = ("-c", "user.name=preview", "-c", "user.email=preview@localhost", "-c", "commit.gpgsign=false")
    run_git(folder, *author, "commit", "--quiet", "--allow-empty", "--message=chore: stand in for the real repository")


def _write_lines(file: Path, records: list[dict]) -> None:
    file.write_text("".join(f"{json.dumps(record)}\n" for record in records))


def _require_stand_in_answers(state: PreviewState, thread_folder: Path) -> None:
    """Cancel a task that does not exist through the preview's backend: the stand-in refuses it, the real factory finds none."""
    status, answer = _post(state, "/api/factory/call", {"action": "tasks.cancel", "params": {"id": "no-such-task"}})
    refusal = answer.get("detail") if isinstance(answer, dict) else None
    is_stand_in = isinstance(refusal, dict) and refusal.get("code") == "refused" and str(thread_folder) in refusal.get("message", "")
    if not is_stand_in:
        raise PreviewError(f"The preview does not use the stand-in for the factory command: {status} {answer}")


def _offer_in_folder_picker(state: PreviewState, thread_folder: Path) -> None:
    status, answer = _post(state, "/api/fileroots/roots", {"path": str(thread_folder)})
    if status != 200:
        raise PreviewError(f"The preview does not offer {thread_folder} for a thread: {status} {answer}")


def _post(state: PreviewState, path: str, body: dict) -> tuple[int, object]:
    """Status and JSON answer of the preview's backend, the text of an error that is no JSON."""
    request = urllib.request.Request(
        f"http://{LOOPBACK}:{state.ports[BACKEND]}{path}", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with DIRECT_OPENER.open(request, timeout=BACKEND_TIMEOUT_SECONDS) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as exc:
        text = exc.read().decode(errors="replace")
        try:
            return exc.code, json.loads(text)
        except ValueError:
            return exc.code, text


def _main(arguments: list[str]) -> int:
    """Feed the preview at the one argument with the plans of the repository of the working directory."""
    if len(arguments) != 1:
        print("usage: python -m lib.previews.preview_plans <preview url>", file=sys.stderr)
        return 2
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))  # so that a feeding cut short removes what it wrote
    repository = main_checkout(Path.cwd())
    if repository is None:
        print(f"{Path.cwd()} is in no git work tree", file=sys.stderr)
        return 1
    try:
        print(feed_preview(arguments[0], repository))
    except (PreviewError, OSError, ValueError, subprocess.SubprocessError) as exc:
        print(f"The preview was not fed with the owner's plans: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
