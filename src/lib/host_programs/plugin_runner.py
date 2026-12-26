"""Runs one plugin's `server.py` in its project's Python, and checks a plugin folder from the command line.

- Standard library only and runs on Python 3.9+: the project's interpreter executes this file, never the backend's packages
- Provides the module `gigachad_plugin` to the plugin: `action`, `changed`, `project` and `data`
- Speaks JSON lines with `lib.host_programs.plugins`: `{id, action, input}` in, `{ready}` or `{failed}` once loaded, then
  `{id, result}` and `{id, error}` out, and `{changed}` at any time, also while loading. The plugin's own prints go to
  stderr and its stdin is empty, so neither it nor a program it starts touches the protocol
- Every call runs in a thread of its own pool, so a slow action never blocks another

Command line (what the `gigachad-plugin` skill uses): `python plugin_runner.py <plugin folder> [--project <folder>]
[--call <action> [<json input>]]` loads the server, compiles the page and lists the actions, or prints one action's result.
"""

from __future__ import annotations

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
import dataclasses
import datetime
import importlib.util
import inspect
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import traceback
import types
from typing import Any, Callable

SERVER_FILE = "server.py"
PAGE_FILE = "page.tsx"
DATA_FOLDER = "data"
MAX_PARALLEL_CALLS = 8
COMPILE_TIMEOUT_SECONDS = 60
# What the app provides to a page at run time, see src/frontend/features/plugins/hostApi.ts.
PAGE_EXTERNALS = ("react", "react/jsx-runtime", "gigachad")


class PageError(Exception):
    """`page.tsx` does not compile; the message is the compiler's."""


def compile_page(page: Path) -> str:
    """*page* and what it imports as one CommonJS script that requires only `PAGE_EXTERNALS`."""
    bun = shutil.which("bun")
    if bun is None:
        raise PageError("bun is not on PATH, page.tsx cannot be compiled")
    externals = [argument for name in PAGE_EXTERNALS for argument in ("--external", name)]
    command = [bun, "build", page.name, "--format=cjs", "--target=browser", *externals]
    try:
        # Production: the development JSX runtime is not among the externals
        done = subprocess.run(
            command, cwd=page.parent, env={**os.environ, "NODE_ENV": "production"},
            capture_output=True, text=True, timeout=COMPILE_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired:
        raise PageError(f"compiling page.tsx took longer than {COMPILE_TIMEOUT_SECONDS} s") from None
    if done.returncode != 0:
        raise PageError(done.stderr.strip() or "page.tsx does not compile")
    return done.stdout


def to_json(value: object) -> object:
    """*value* as JSON values: dataclasses, paths, dates, sets and numpy values converted, NaN and infinities null."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(key): to_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [to_json(item) for item in value]
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {field.name: to_json(getattr(value, field.name)) for field in dataclasses.fields(value)}
    if isinstance(value, (datetime.date, datetime.time)):
        return value.isoformat()
    if hasattr(value, "tolist"):  # numpy arrays and scalars
        return to_json(value.tolist())
    return str(value)


class Plugin:
    """The loaded actions of one plugin."""

    def __init__(self, folder: Path, project: Path | None, on_changed: Callable[[], None]) -> None:
        self.folder = folder
        self.project = project
        self._on_changed = on_changed
        self._actions: dict[str, tuple[Callable[..., Any], list[str]]] = {}

    def load(self) -> None:
        """Execute `server.py` with `gigachad_plugin` importable, the plugin folder and the project folder on the path."""
        data = self.folder / DATA_FOLDER
        data.mkdir(exist_ok=True)
        module = types.ModuleType("gigachad_plugin")
        module.__dict__.update(action=self._register, changed=self._on_changed, project=self.project, data=data)
        sys.modules[module.__name__] = module
        sys.path[:0] = [str(self.folder), *([str(self.project)] if self.project else [])]
        spec = importlib.util.spec_from_file_location("plugin_server", self.folder / SERVER_FILE)
        assert spec is not None and spec.loader is not None
        server = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = server
        spec.loader.exec_module(server)

    def _register(self, function: Callable[..., Any] | None = None, *, watch: str | list[str] = ()) -> Callable[..., Any]:
        """`@action` or `@action(watch="runs/**/*.json")`: pages reload their data when a matching file changes.

        Patterns are relative to the project's folder, or absolute.
        """
        if function is None:
            return lambda decorated: self._register(decorated, watch=watch)
        patterns = [watch] if isinstance(watch, str) else list(watch)
        if climbing := [pattern for pattern in patterns if ".." in Path(pattern).parts]:
            raise ValueError(f"watch={climbing[0]!r}: use an absolute pattern for files outside the project, not '..'")
        self._actions[function.__name__] = (function, patterns)
        return function

    def describe(self) -> list[dict[str, Any]]:
        return [
            {
                "name": name,
                "signature": f"{name}{inspect.signature(function)}",
                "description": inspect.getdoc(function) or "",
                "watch": watch,
            }
            for name, (function, watch) in self._actions.items()
        ]

    def call(self, name: str, arguments: dict[str, Any]) -> object:
        """The JSON result of action *name*. Raises LookupError for an unknown one, TypeError for arguments it does not take."""
        if name not in self._actions:
            raise LookupError(f"No action {name!r}. Actions: {', '.join(self._actions) or 'none'}")
        function, _watch = self._actions[name]
        inspect.signature(function).bind(**arguments)
        result = function(**arguments)
        return to_json(asyncio.run(result) if inspect.iscoroutine(result) else result)


def _error_text(error: BaseException) -> str:
    """The error and where the plugin raised it."""
    frames = traceback.extract_tb(error.__traceback__)
    place = f" ({Path(frames[-1].filename).name}, line {frames[-1].lineno})" if frames else ""
    return f"{type(error).__name__}: {error}{place}"


def serve(folder: Path, project: Path | None) -> None:
    """Answer calls from stdin until it closes, which it does when the backend ends."""
    out = os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    # Private too: a program an action starts inherits stdin and would read the calls meant for this loop
    requests = os.fdopen(os.dup(sys.stdin.fileno()), encoding="utf-8")
    nothing = os.open(os.devnull, os.O_RDONLY)
    os.dup2(nothing, sys.stdin.fileno())
    os.close(nothing)
    lock = threading.Lock()

    def send(message: dict[str, Any]) -> None:
        with lock:
            out.write(json.dumps(message) + "\n")
            out.flush()

    plugin = Plugin(folder, project, lambda: send({"changed": True}))
    try:
        plugin.load()
    except BaseException:  # noqa: BLE001 - whatever the plugin raises, sys.exit included, is its load failure
        send({"failed": traceback.format_exc()})
        return
    send({"ready": plugin.describe()})

    def answer(request: dict[str, Any]) -> None:
        try:
            send({"id": request["id"], "result": plugin.call(request["action"], request["input"])})
        except BaseException as error:  # noqa: BLE001 - one failing action must not end the server
            traceback.print_exc()
            send({"id": request["id"], "error": _error_text(error)})

    with ThreadPoolExecutor(MAX_PARALLEL_CALLS) as pool:
        for line in requests:
            pool.submit(answer, json.loads(line))
    os._exit(0)  # threads the plugin started must not keep it alive


def check(folder: Path, project: Path | None, call: list[str] | None) -> None:
    """Load the plugin like the app does and print what it offers, or the result of one action."""
    json.loads((folder / "plugin.json").read_text())
    plugin = Plugin(folder, project, lambda: None)
    if (folder / SERVER_FILE).is_file():
        plugin.load()
    if call:
        print(json.dumps(plugin.call(call[0], json.loads(call[1]) if len(call) > 1 else {}), indent=2, ensure_ascii=False))
        return
    if (folder / PAGE_FILE).is_file():
        compile_page(folder / PAGE_FILE)
        print("page.tsx compiles")
    for entry in plugin.describe():
        watch = f"  [watch: {', '.join(entry['watch'])}]" if entry["watch"] else ""
        print(f"action {entry['signature']}{watch}")


def _leave_own_folder() -> None:
    """Take this script's folder off the path: the backend's `jupyter.py` or `plugins.py` would shadow the project's packages."""
    own = Path(__file__).resolve().parent
    sys.path[:] = [entry for entry in sys.path if Path(entry).resolve() != own]


if __name__ == "__main__":
    _leave_own_folder()
    parser = argparse.ArgumentParser(description="Check a gigachad plugin")
    parser.add_argument("folder", type=Path)
    parser.add_argument("--project", type=Path, help="the project's folder")
    parser.add_argument("--call", nargs="+", metavar=("ACTION", "JSON"), help="run one action with a JSON object as input")
    parser.add_argument("--serve", action="store_true", help=argparse.SUPPRESS)
    options = parser.parse_args()
    plugin_folder = options.folder.expanduser().resolve()
    project_folder = options.project.expanduser().resolve() if options.project else None
    if options.serve:
        serve(plugin_folder, project_folder)
    else:
        if project_folder:
            os.chdir(project_folder)
        check(plugin_folder, project_folder, options.call)
