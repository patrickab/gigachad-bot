"""Project plugins: folders that add a page, a server or both to one project.

- A plugin is `~/.config/gigachad/plugins/<project slug>/<plugin>/` (root: `GIGACHAD_PLUGINS_DIR`) with `plugin.json`
  (`title`, `description`), a page (`page.tsx` or `page.html`), `server.py` (its actions) and `data/` (its own state)
- Listing reads `plugin.json` only: no plugin code runs before its page is opened or an agent calls it
- `PluginHost` runs each `server.py` as a process of its own (`lib.host_programs.plugin_runner`), in the project's folder and `.venv`.
  It starts on demand, again once a `.py` of the plugin changed, and stops `IDLE_SECONDS` after the last page closed
  and the last call ended
- Open pages hear `changed` (read the data again: a watched project file changed, or the server says so) and `reload`
  (a file of the plugin changed)
- One host serves all backend workers: it runs in the plugin service, routes reach it through `lib.host_programs.plugin_service`
- The process has the rights of the backend's user: every route to it needs host access or genai-host's token
"""

from __future__ import annotations

import asyncio
from collections import deque
import contextlib
from dataclasses import dataclass, field
import fnmatch
import itertools
import json
import logging
import os
from pathlib import Path
import re
import signal
import sys
from typing import TYPE_CHECKING, Any, Literal

from lib.foundation.process_owner import owned_environment, user_program_environment
from lib.host_files.file_watch import FileWatcher
from lib.host_files.project_folder import belongs_to
from lib.host_programs.plugin_runner import DATA_FOLDER, PAGE_FILE, SERVER_FILE, PageError, compile_page

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Iterable

    Listener = Callable[[Literal["changed", "reload"]], Awaitable[None]]

log = logging.getLogger(__name__)

IDLE_SECONDS = 600
START_TIMEOUT_SECONDS = 60
STOP_TIMEOUT_SECONDS = 2
# One answer is one line: room for large tables.
MAX_LINE_BYTES = 64 * 1024 * 1024
STDERR_LINES = 30
HTML_PAGE_FILE = "page.html"
_NAME = re.compile(r"[a-z0-9][a-z0-9_-]*")
_WILDCARDS = frozenset("*?[")
_RUNNER = Path(__file__).with_name("plugin_runner.py")


class PluginNotFound(LookupError):
    """No such plugin, or it has no page."""


class PluginFailed(Exception):
    """The plugin's own failure: its server does not start or ended, its page does not compile, its action raised."""


@dataclass(frozen=True)
class Plugin:
    project: str
    name: str
    folder: Path
    title: str
    description: str
    # Why `plugin.json` is unusable; the plugin is still listed, so the mistake is visible.
    error: str | None = None


@dataclass(frozen=True)
class Page:
    kind: Literal["tsx", "html"]
    # Compiled CommonJS for `tsx`, the document for `html`.
    source: str


def plugins_root() -> Path:
    override = os.environ.get("GIGACHAD_PLUGINS_DIR")
    return Path(override) if override else Path.home() / ".config" / "gigachad" / "plugins"


def _project_folder(project: str) -> Path | None:
    """The plugins folder of *project*, None for a slug that is no single folder name."""
    return plugins_root() / project if project and Path(project).name == project and project != ".." else None


def _read(project: str, folder: Path) -> Plugin:
    try:
        manifest = json.loads((folder / "plugin.json").read_text())
        if not isinstance(manifest, dict):
            raise ValueError("must hold a JSON object")
    except (OSError, ValueError) as error:
        return Plugin(project, folder.name, folder, folder.name, "", error=f"plugin.json: {error}")
    title, description = manifest.get("title"), manifest.get("description")
    return Plugin(project, folder.name, folder, str(title or folder.name), str(description or ""))


def project_plugins(project: str) -> list[Plugin]:
    """The plugins of *project*, by title: its folders that hold a `plugin.json`."""
    root = _project_folder(project)
    if root is None or not root.is_dir():
        return []
    folders = [folder for folder in root.iterdir() if _NAME.fullmatch(folder.name) and (folder / "plugin.json").is_file()]
    return sorted((_read(project, folder) for folder in folders), key=lambda plugin: plugin.title.lower())


def all_plugins() -> dict[str, list[Plugin]]:
    """The plugins of every project that has one, by project slug."""
    root = plugins_root()
    projects = sorted(folder.name for folder in root.iterdir() if folder.is_dir()) if root.is_dir() else []
    return {project: found for project in projects if (found := project_plugins(project))}


def get_plugin(project: str, name: str) -> Plugin:
    plugin = next((plugin for plugin in project_plugins(project) if plugin.name == name), None)
    if plugin is None:
        raise PluginNotFound(f"Project {project} has no plugin {name}")
    return plugin


def read_page(plugin: Plugin) -> Page:
    """The plugin's page, compiled when it is React. Blocks on the compiler."""
    if (plugin.folder / PAGE_FILE).is_file():
        try:
            return Page("tsx", compile_page(plugin.folder / PAGE_FILE))
        except PageError as error:
            raise PluginFailed(str(error)) from error
    try:
        return Page("html", (plugin.folder / HTML_PAGE_FILE).read_text())
    except FileNotFoundError:
        raise PluginNotFound(f"{plugin.title} has no page") from None


def move_project(old: str, new: str) -> None:
    """Take a renamed project's plugins along, unless the new name already has some."""
    source, target = _project_folder(old), _project_folder(new)
    if old == new or source is None or target is None or not source.is_dir():
        return
    if target.exists():
        log.warning("Plugins of the renamed project stay in %s: %s exists", source, target)
        return
    source.rename(target)


def glob_matches(path: Path, pattern: str) -> bool:
    """Whether the relative *path* matches *pattern*, where `**` stands for any number of folders."""

    def matches(parts: tuple[str, ...], patterns: tuple[str, ...]) -> bool:
        if not patterns:
            return not parts
        if patterns[0] == "**":
            return any(matches(parts[skipped:], patterns[1:]) for skipped in range(len(parts) + 1))
        return bool(parts) and fnmatch.fnmatchcase(parts[0], patterns[0]) and matches(parts[1:], patterns[1:])

    return matches(path.parts, Path(pattern).parts)


def _is_watched(path: Path, project: Path, pattern: str) -> bool:
    """Whether the absolute *path* matches *pattern*, which is absolute or relative to *project*."""
    if Path(pattern).is_absolute():
        return glob_matches(path, pattern)
    return path.is_relative_to(project) and glob_matches(path.relative_to(project), pattern)


def _watched_folder(project: Path, pattern: str) -> Path:
    """The deepest folder that holds every match of *pattern*: its parts before the first wildcard."""
    parts = Path(pattern).parts
    fixed = tuple(itertools.takewhile(lambda part: _WILDCARDS.isdisjoint(part), parts))
    return project.joinpath(*(fixed[:-1] if fixed == parts else fixed))


def _interpreter(project: Path | None) -> str:
    python = project / ".venv" / "bin" / "python" if project else None
    return str(python) if python and python.is_file() else sys.executable


def _environment() -> dict[str, str]:
    """A user program's environment without the backend's Python set-up, which would leak its packages into the project's Python."""
    foreign = {"PYTHONPATH", "PYTHONHOME"}
    return owned_environment({key: value for key, value in user_program_environment().items() if key not in foreign})


class _Server:
    """One running `server.py`."""

    def __init__(
        self, process: asyncio.subprocess.Process, project: Path | None, stamp: float, on_changed: Callable[[], None]
    ) -> None:
        self._process = process
        self.project = project
        self.stamp = stamp
        self.actions: list[dict[str, Any]] = []
        self._on_changed = on_changed
        self._ids = itertools.count()
        self._pending: dict[int, asyncio.Future[Any]] = {}
        self._stderr: deque[str] = deque(maxlen=STDERR_LINES)
        self._readers = [asyncio.create_task(self._read_errors())]

    @classmethod
    async def start(cls, plugin: Plugin, project: Path | None, stamp: float, on_changed: Callable[[], None]) -> _Server:
        if project and not project.is_dir():
            raise PluginFailed(f"The project's folder {project} does not exist")
        arguments = [str(_RUNNER), str(plugin.folder), *(["--project", str(project)] if project else []), "--serve"]
        interpreter = _interpreter(project)
        try:
            process = await asyncio.create_subprocess_exec(
                interpreter, "-u", *arguments,
                cwd=project or plugin.folder, env=_environment(), start_new_session=True, limit=MAX_LINE_BYTES,
                stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            )
        except OSError as error:
            raise PluginFailed(f"{interpreter} cannot run server.py: {error}") from error
        server = cls(process, project, stamp, on_changed)
        try:
            async with asyncio.timeout(START_TIMEOUT_SECONDS):
                server.actions = await server._loaded_actions()
        except TimeoutError:
            await server.stop()
            raise PluginFailed(f"server.py did not load within {START_TIMEOUT_SECONDS} s") from None
        except BaseException:  # it does not load or the caller left: nobody else would stop the process
            await server.stop()
            raise
        server._readers.append(asyncio.create_task(server._read_answers()))
        return server

    @property
    def is_running(self) -> bool:
        return self._process.returncode is None and not self._readers[-1].done()

    async def call(self, action: str, arguments: dict[str, Any]) -> object:
        assert self._process.stdin is not None
        call_id = next(self._ids)
        answer = self._pending[call_id] = asyncio.get_running_loop().create_future()
        try:
            self._process.stdin.write(json.dumps({"id": call_id, "action": action, "input": arguments}).encode() + b"\n")
            with contextlib.suppress(ConnectionError):  # it ended: `_read_answers` fails the call with its last output
                await self._process.stdin.drain()
            return await answer
        finally:
            self._pending.pop(call_id, None)

    async def stop(self) -> None:
        """End the process and everything it started; open calls fail."""
        for signal_number in (signal.SIGTERM, signal.SIGKILL):
            with contextlib.suppress(ProcessLookupError):
                os.killpg(self._process.pid, signal_number)
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._process.wait(), STOP_TIMEOUT_SECONDS)
                break
        self._fail_pending("The plugin was stopped")
        for reader in self._readers:
            reader.cancel()
        await asyncio.gather(*self._readers, return_exceptions=True)

    async def _message(self) -> dict[str, Any] | None:
        assert self._process.stdout is not None
        line = await self._process.stdout.readline()
        return json.loads(line) if line else None

    async def _loaded_actions(self) -> list[dict[str, Any]]:
        """The actions the server offers once `server.py` is loaded.

        A `changed` sent while loading is dropped: whoever starts the server reads its data afterwards.
        """
        while (message := await self._message()) is not None:
            if "ready" in message:
                return message["ready"]
            if "failed" in message:
                raise PluginFailed(f"server.py does not load\n{message['failed']}")
        raise PluginFailed(f"server.py does not load\n{await self._last_errors()}")

    async def _read_answers(self) -> None:
        try:
            while (message := await self._message()) is not None:
                if "changed" in message:
                    self._on_changed()
                    continue
                answer = self._pending.get(message["id"])
                if answer is None or answer.done():
                    continue
                if "error" in message:
                    answer.set_exception(PluginFailed(message["error"]))
                else:
                    answer.set_result(message["result"])
        except ValueError as error:
            log.warning("A plugin sent an unreadable answer: %s", error)
            self._fail_pending(f"The answer could not be read: {error}")
        self._fail_pending(f"server.py ended\n{await self._last_errors()}")

    async def _read_errors(self) -> None:
        assert self._process.stderr is not None
        with contextlib.suppress(ValueError):
            async for line in self._process.stderr:
                self._stderr.append(line.decode(errors="replace"))

    async def _last_errors(self) -> str:
        """The end of the ended process's stderr; what it started may still hold the pipe, so the wait is bounded."""
        await asyncio.wait([self._readers[0]], timeout=1)
        return "".join(self._stderr).strip()

    def _fail_pending(self, message: str) -> None:
        for answer in self._pending.values():
            if not answer.done():
                answer.set_exception(PluginFailed(message))


@dataclass
class _Running:
    """What the host holds of one plugin in use."""

    plugin: Plugin
    project: Path | None
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    server: _Server | None = None
    listeners: set[Listener] = field(default_factory=set)
    watcher: FileWatcher | None = None
    calls: int = 0
    idle: asyncio.TimerHandle | None = None


class PluginHost:
    """Starts, watches and stops the servers of the plugins in use. Lives on the event loop."""

    def __init__(self) -> None:
        self._running: dict[tuple[str, str], _Running] = {}
        self._tasks: set[asyncio.Task[None]] = set()

    async def actions(self, plugin: Plugin, project: Path | None) -> list[dict[str, Any]]:
        """The plugin's actions, `[]` without a `server.py`; starts its server."""
        async with self._use(plugin, project) as running:
            server = await self._server(running)
            return server.actions if server else []

    async def call(self, plugin: Plugin, project: Path | None, action: str, arguments: dict[str, Any]) -> object:
        async with self._use(plugin, project) as running:
            server = await self._server(running)
            if server is None:
                raise PluginNotFound(f"{plugin.title} has no {SERVER_FILE}")
            return await server.call(action, arguments)

    @contextlib.asynccontextmanager
    async def page(self, plugin: Plugin, project: Path | None, listener: Listener) -> AsyncIterator[asyncio.Future[None]]:
        """Keep the plugin running and report its changes to *listener* while its page is open.

        Yields a future that is done once the host is gone, here never: this host ends with its caller.
        """
        async with self._use(plugin, project) as running:
            running.listeners.add(listener)
            try:
                with contextlib.suppress(PluginFailed):  # the page's own calls show why
                    await self._server(running)
                if running.watcher is None:
                    self._watch(running)
                yield asyncio.get_running_loop().create_future()
            finally:
                running.listeners.discard(listener)
                if not running.listeners and running.watcher:
                    watcher, running.watcher = running.watcher, None
                    await watcher.close()

    async def close(self) -> None:
        for running in list(self._running.values()):
            await self._stop(running)

    @contextlib.asynccontextmanager
    async def _use(self, plugin: Plugin, project: Path | None) -> AsyncIterator[_Running]:
        """The plugin's entry, held for one call or open page; the last one out starts the idle clock."""
        key = (plugin.project, plugin.name)
        running = self._running.setdefault(key, _Running(plugin, project))
        # The folder may be linked or mounted while the plugin runs; a caller that knows none leaves the known one
        running.project = project or running.project
        running.calls += 1
        if running.idle:
            running.idle.cancel()
            running.idle = None
        try:
            yield running
        finally:
            running.calls -= 1
            if running.calls == 0:
                loop = asyncio.get_running_loop()
                running.idle = loop.call_later(IDLE_SECONDS, lambda: self._spawn(self._stop_idle(running)))

    async def _stop_idle(self, running: _Running) -> None:
        if running.calls == 0:
            await self._stop(running)

    async def _stop(self, running: _Running) -> None:
        self._running.pop((running.plugin.project, running.plugin.name), None)
        if running.idle:
            running.idle.cancel()
        if running.watcher:
            await running.watcher.close()
        if running.server:
            await running.server.stop()

    async def _server(self, running: _Running) -> _Server | None:
        """The running server, started again when it ended or its code or project folder changed; None without a `server.py`."""
        async with running.lock:
            folder = running.plugin.folder
            stamp = max((file.stat().st_mtime for file in folder.glob("*.py")), default=0.0)
            server, project = running.server, running.project
            if server and server.is_running and (server.stamp, server.project) == (stamp, project):
                return server
            if running.server:
                await running.server.stop()
                running.server = None
            if not (folder / SERVER_FILE).is_file():
                return None
            running.server = await _Server.start(
                running.plugin, project, stamp, lambda: self._spawn(self._announce(running, "changed"))
            )
            if running.watcher:
                self._watch(running)  # its actions may watch other files now
            return running.server

    def _watch(self, running: _Running) -> None:
        """Watch the plugin's folder and the project folders its actions name."""
        plugin, project = running.plugin, running.project
        patterns = [pattern for action in (running.server.actions if running.server else []) for pattern in action["watch"]]
        watched = {_watched_folder(project, pattern) for pattern in patterns} if project else set()
        if missing := [str(folder) for folder in watched if not folder.is_dir()]:
            log.warning("Plugin %s/%s watches folders that do not exist: %s", plugin.project, plugin.name, missing)

        async def report(changed: str) -> None:
            path = Path(changed)
            if path == plugin.folder:
                return  # its watch started, no file of the plugin changed
            if path.is_relative_to(plugin.folder):
                part = path.relative_to(plugin.folder).parts[0]
                if part not in {DATA_FOLDER, "__pycache__"}:
                    await self._announce(running, "reload")
            elif project and any(_is_watched(path, project, pattern) for pattern in patterns):
                await self._announce(running, "changed")

        if running.watcher:
            self._spawn(running.watcher.close())
        running.watcher = FileWatcher(report)
        running.watcher.replace([], [plugin.folder, *(folder for folder in watched if folder.is_dir())])

    async def _announce(self, running: _Running, event: Literal["changed", "reload"]) -> None:
        for listener in list(running.listeners):
            with contextlib.suppress(Exception):  # a page that just closed must not keep the others from hearing it
                await listener(event)

    def _spawn(self, work: Awaitable[None]) -> None:
        task = asyncio.ensure_future(work)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)


def projects_of_folder(states: Iterable[tuple[str, dict[str, Any]]], folder: Path) -> list[str]:
    """Slugs of the projects among `(slug, project state)` that belong to *folder* (`lib.host_files.project_folder.belongs_to`)."""
    found = [slug for slug, state in states if belongs_to(slug, state.get("linked_root"), str(folder))]
    return list(dict.fromkeys(found))


# This process's own host: the plugin service's, or the one of a backend that runs without it (`lib.host_programs.plugin_service`).
host = PluginHost()
