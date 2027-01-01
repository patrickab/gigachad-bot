"""What benchmarks of static frontend exports share: serving and naming the builds, and a browser's input and traces.

- A build and the backend share one origin, as in production; `ServedBuild` can add frames to the backend's WebSockets
- Results are recorded under the commit of their build, or not at all where that commit is not certain
"""

import argparse
import asyncio
from collections.abc import AsyncIterator, Iterator, Sequence
from concurrent.futures import Future
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from itertools import count
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from threading import Thread
from time import monotonic, sleep
from typing import Any, NamedTuple, TypedDict

import httpx
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import Response
from starlette.routing import Mount, Route, WebSocketRoute
from starlette.staticfiles import StaticFiles
from starlette.websockets import WebSocket
import uvicorn
from websockets.asyncio.client import connect as connect_websocket
from websockets.sync.client import ClientConnection

from perf.bench.common import REPOSITORY
from perf.recorder import Instance, start_recording, stop_recording

sys.path.append(str(REPOSITORY / "src"))

from backend.reverse_proxy import METHODS, relay_websocket, streaming_response  # noqa: E402
from backend.ui import UiFiles  # noqa: E402
from lib.foundation.upstream import forwardable_headers  # noqa: E402

BUILD_FOLDER = Path("src/frontend/out")
BUILD_COMMAND = "npm --prefix src/frontend run build"
# What a build reads
BUILD_SOURCES = ("src/frontend", "deploy/addresses.json")
BUILD_SUBMODULE = Path("src/frontend/packages/deepfocus-ambient")
# Read by a build, but ignored by git
IGNORED_BUILD_SETTINGS = (Path("src/frontend/.env"), Path("src/frontend/.env.local"))
# Not a loopback name: under one the page talks to the development backend, whichever backend is measured
PAGE_HOST = "benchmark.localhost"
REPLACED_HEADERS = frozenset({"host", "origin", "content-length"})
# The WebSocket client writes these itself
WEBSOCKET_HANDSHAKE_HEADERS = frozenset(
    {"sec-websocket-key", "sec-websocket-version", "sec-websocket-extensions", "sec-websocket-protocol"}
)

REST_SECONDS = 1
EFFECT_TIMEOUT_SECONDS = 50
BLOCKING_FRAME_MS = 50
# Each gesture the benchmark makes sends the page at least one of these
INPUT_EVENT_TYPES = frozenset({"pointerdown", "pointermove", "keydown", "wheel"})
MEASURED_CATEGORIES = ("devtools.timeline", "blink.user_timing")


class MeasurementError(RuntimeError):
    """An action did not have its effect, or the trace does not show it."""


class TraceEvent(TypedDict):
    name: str
    ph: str
    ts: float
    pid: int
    args: dict[str, Any]


class BuildOrigin(NamedTuple):
    """The commit a build holds for certain, and when it was built."""

    checkout: Path
    commit: str
    built_at: float


@dataclass(frozen=True)
class Build:
    label: str
    folder: Path
    origin: BuildOrigin | None


@dataclass(frozen=True)
class ServedBuild:
    url: str
    app: Starlette

    def wait_until_quiet(self) -> None:
        """Wait until the page has had every answer it asked for, and for `REST_SECONDS` asked for nothing."""
        deadline = monotonic() + EFFECT_TIMEOUT_SECONDS
        quiet_since = monotonic()
        while monotonic() - quiet_since < REST_SECONDS:
            if monotonic() > deadline:
                raise MeasurementError("The app did not come to rest after its start")
            sleep(0.05)
            if self.app.state.unanswered_count > 0:
                quiet_since = monotonic()

    def send_to_page(
        self, path: str, frames: Sequence[str], *, interval_seconds: float, frames_at_once: int = 1,
    ) -> Future[None]:
        """Send *frames* at that pace over the page's open WebSocket of *path*, between what the backend sends.

        With *frames_at_once* above 1 each waits until the last of its bunch is due.
        """
        websocket: WebSocket | None = self.app.state.websockets.get(path)
        if websocket is None:
            raise MeasurementError(f"The page has no WebSocket at {path}")

        async def send_all() -> None:
            started_at = monotonic()
            for number, frame in enumerate(frames):
                last_of_bunch = number - number % frames_at_once + frames_at_once - 1
                await asyncio.sleep(started_at + last_of_bunch * interval_seconds - monotonic())
                await websocket.send_text(frame)

        return asyncio.run_coroutine_threadsafe(send_all(), self.app.state.loop)


class Shown(NamedTuple):
    """An input or a frame and when its picture was on screen, in ms of the trace's clock."""

    began: float
    shown: float

    @property
    def ms(self) -> float:
        return self.shown - self.began


class Trace:
    """What the browser recorded of one action, in the page that got its input."""

    def __init__(self, events: Sequence[TraceEvent]) -> None:
        # Not by EventTiming, which has no entry for a wheel
        input_processes = (
            event["pid"] for event in events
            if event["name"] == "EventDispatch" and event["args"]["data"]["type"] in INPUT_EVENT_TYPES
        )
        page_process = next(input_processes, None)
        if page_process is None:
            raise MeasurementError("The page got no input")
        page_events = [event for event in events if event["pid"] == page_process]
        self._events = sorted(page_events, key=lambda event: event["ts"])

    def inputs(self, kind: str) -> list[Shown]:
        """The events of *kind*, such as `pointerup`, in their order."""
        timings = [event for event in self._named("EventTiming", "b") if event["args"]["data"]["type"] == kind]
        if not timings:
            raise MeasurementError(f"The page got no {kind}")
        starts = [event["ts"] / 1000 for event in timings]
        return [Shown(start, start + event["args"]["data"]["duration"]) for start, event in zip(starts, timings, strict=True)]

    def frames(self) -> list[Shown]:
        """The frames the page drew, each from the first script that led to it."""
        starts = {event["args"]["id"]: event["ts"] / 1000 for event in self._named("AnimationFrame", "b")}
        presentations = self._named("AnimationFrame::Presentation", "n")
        # The first frames may have begun before the trace
        return [
            Shown(starts[frame_id], event["ts"] / 1000)
            for event in presentations if (frame_id := event["args"]["id"]) in starts
        ]

    def long_frame_count(self) -> int:
        """Frames whose script and layout took longer than `BLOCKING_FRAME_MS`, whether or not they got to a picture."""
        # One follows the other: a page works on a single frame at a time
        ends = iter([event["ts"] / 1000 for event in self._named("AnimationFrame", "e")])
        starts = [event["ts"] / 1000 for event in self._named("AnimationFrame", "b")]
        durations = [next((end for end in ends if end > start), start) - start for start in starts]
        return sum(duration > BLOCKING_FRAME_MS for duration in durations)

    def frame_of_mark(self, name: str) -> Shown:
        marks = [event for event in self._events if event["name"] == name]
        if not marks:
            raise MeasurementError(f"The trace holds no mark {name}")
        return self._frame_during(marks[0], self.frames())

    def marks(self, prefix: str) -> list[tuple[str, Shown]]:
        """What follows *prefix* in the names of the marks that begin with it, each with its frame, in their order."""
        frames = self.frames()
        marks = [event for event in self._events if event["name"].startswith(prefix)]
        return [(event["name"].removeprefix(prefix), self._frame_during(event, frames)) for event in marks]

    def frame_of_last(self, kind: str) -> Shown:
        """The frame that shows the last input of *kind*, which may be a move: `inputs` holds none of those."""
        return self._frame_during(self._dispatches(kind)[-1], self.frames())

    def first_dispatch(self, kind: str) -> float:
        """When the page's script was first told of an input of *kind*."""
        return self._dispatches(kind)[0]["ts"] / 1000

    def _dispatches(self, kind: str) -> list[TraceEvent]:
        dispatches = [event for event in self._named("EventDispatch", "X") if event["args"]["data"]["type"] == kind]
        if not dispatches:
            raise MeasurementError(f"The page got no {kind}")
        return dispatches

    @staticmethod
    def _frame_during(event: TraceEvent, frames: Sequence[Shown]) -> Shown:
        # The latest that had begun: an earlier one may only still wait for its picture
        return max(frame for frame in frames if frame.began <= event["ts"] / 1000)

    def _named(self, name: str, phase: str) -> list[TraceEvent]:
        return [event for event in self._events if event["name"] == name and event["ph"] == phase]


class DevTools:
    """A second line to the tab of a `Page`: input, scripts and traces."""

    def __init__(self, connection: ClientConnection, page_url: str) -> None:
        self._connection = connection
        self._command_ids = count(1)
        self._tab_session: str | None = None
        self._trace_events: list[TraceEvent] = []
        self._is_tracing = False
        self._gpu = self.call("SystemInfo.getInfo")["gpu"]
        self._version: str = self.call("Browser.getVersion")["product"]
        targets = self.call("Target.getTargets")["targetInfos"]
        tab = next(target for target in targets if target["type"] == "page" and target["url"].startswith(page_url))
        self._tab_session = self.call("Target.attachToTarget", targetId=tab["targetId"], flatten=True)["sessionId"]

    def is_painting_on_gpu(self) -> bool:
        is_software = any(name in self._renderer().lower() for name in ("swiftshader", "llvmpipe"))
        return self._gpu["featureStatus"]["rasterization"].startswith("enabled") and not is_software

    def describe_browser(self) -> str:
        pixel_ratio = self.evaluate("devicePixelRatio")
        painting = f"paints on the GPU ({self._renderer()})" if self.is_painting_on_gpu() else "paints without a GPU"
        viewport = self.evaluate("`${innerWidth}x${innerHeight}`")
        return f"{self._version}, {painting}, viewport {viewport} at device pixel ratio {pixel_ratio}"

    def call(self, method: str, **parameters: object) -> dict[str, Any]:
        command_id = self.send(method, **parameters)
        while (answer := self._receive()).get("id") != command_id:
            pass
        if "error" in answer:
            raise MeasurementError(f"{method}: {answer['error']}")
        return answer["result"]

    def send(self, method: str, **parameters: object) -> int:
        """Send a command without waiting for its answer; its id."""
        command_id = next(self._command_ids)
        session = {"sessionId": self._tab_session} if self._tab_session else {}
        self._connection.send(json.dumps({"id": command_id, "method": method, "params": parameters, **session}))
        return command_id

    def evaluate(self, expression: str) -> object:
        """What *expression* is in the page, once its promise is fulfilled."""
        answer = self.call("Runtime.evaluate", expression=expression, awaitPromise=True, returnByValue=True)
        if "exceptionDetails" in answer:
            raise MeasurementError(answer["exceptionDetails"]["exception"].get("description", expression))
        return answer["result"].get("value")

    @contextmanager
    def tracing(self, categories: Sequence[str]) -> Iterator[list[TraceEvent]]:
        """Trace the block; the events are in the list once it ended."""
        self._trace_events = events = []
        self.call("Tracing.start", traceConfig={"includedCategories": categories, "excludedCategories": ["*"]})
        yield events
        self._is_tracing = True
        self.call("Tracing.end")
        while self._is_tracing:
            self._receive()

    def slow_cpu(self, factor: int) -> None:
        """Let the page's scripts and layout take *factor* times as long; 1 is full speed."""
        self.call("Emulation.setCPUThrottlingRate", rate=factor)

    def press_key(self, character: str) -> None:
        """Press and release the key of a lower-case letter or a space, without waiting for the page to take it."""
        code = "Space" if character == " " else f"Key{character.upper()}"
        key = {"key": character, "code": code, "windowsVirtualKeyCode": ord(character.upper())}
        self.send("Input.dispatchKeyEvent", type="keyDown", text=character, **key)
        self.send("Input.dispatchKeyEvent", type="keyUp", **key)

    def _renderer(self) -> str:
        return self._gpu.get("auxAttributes", {}).get("glRenderer", "unknown renderer")

    def _receive(self) -> dict[str, Any]:
        message: dict[str, Any] = json.loads(self._connection.recv(timeout=2 * EFFECT_TIMEOUT_SECONDS))
        match message.get("method"):
            case "Tracing.dataCollected":
                self._trace_events += message["params"]["value"]
            case "Tracing.tracingComplete":
                self._is_tracing = False
                if message["params"]["dataLossOccurred"]:
                    raise MeasurementError("The browser's trace is incomplete")
        return message


def at_pace[T](things: Sequence[T], interval_seconds: float) -> Iterator[T]:
    """Each thing when it is due after the one before."""
    started_at = monotonic()
    for number, thing in enumerate(things, 1):
        sleep(max(0, started_at + number * interval_seconds - monotonic()))
        yield thing


def add_build_argument(parser: argparse.ArgumentParser) -> None:
    """Add the repeatable `--build`; `chosen_builds` reads it."""
    parser.add_argument(
        "--build", type=build_argument, action="append", dest="builds", metavar="LABEL=FOLDER",
        help=f"a static export of the frontend, repeatable (default: {BUILD_FOLDER} of the checkout this runs from)",
    )


def chosen_builds(parser: argparse.ArgumentParser, arguments: argparse.Namespace) -> list[Build]:
    builds: list[Build] = arguments.builds or [default_build(parser)]
    if len({build.label for build in builds}) < len(builds):
        parser.error("each --build needs a label of its own")
    return builds


def default_build(parser: argparse.ArgumentParser) -> Build:
    try:
        return build_argument(f"this={REPOSITORY / BUILD_FOLDER}")
    except argparse.ArgumentTypeError as error:
        parser.error(str(error))


def build_argument(text: str) -> Build:
    label, _, path = text.partition("=")
    if not (label and path):
        raise argparse.ArgumentTypeError(f"{text} is not LABEL=FOLDER")
    folder = Path(path).resolve()
    if not (folder / "index.html").is_file():
        raise argparse.ArgumentTypeError(f"{folder} holds no build: run `{BUILD_COMMAND}` in its checkout")
    return Build(label, folder, origin_of(folder))


def origin_of(build_folder: Path) -> BuildOrigin | None:
    """What *build_folder* was built from, None unless that is its checkout's present commit for certain."""
    if build_folder.parts[-len(BUILD_FOLDER.parts):] != BUILD_FOLDER.parts:
        return None
    checkout = build_folder.parents[len(BUILD_FOLDER.parts) - 1]
    # Next.js writes it as a build starts
    start_marker = build_folder.parent / ".next" / "package.json"
    if not (checkout / ".git").exists() or not start_marker.exists():
        return None
    built_at = start_marker.stat().st_mtime
    is_other_build = built_at > (build_folder / "index.html").stat().st_mtime
    has_uncommitted_sources = git(checkout, "status", "--porcelain", "--", *BUILD_SOURCES) != ""
    # In a worktree it is a plain copy, which git calls clean whatever it holds
    is_submodule_unchecked = not (checkout / BUILD_SUBMODULE / ".git").exists()
    has_ignored_settings = any((checkout / path).exists() for path in IGNORED_BUILD_SETTINGS)
    if is_other_build or has_uncommitted_sources or is_submodule_unchecked or has_ignored_settings:
        return None
    # They show an edit that was taken back since, and a switch to another commit
    sources = git(checkout, "ls-files", "--recurse-submodules", "--", *BUILD_SOURCES).splitlines()
    head_log = git(checkout, "rev-parse", "--git-path", "logs/HEAD")
    has_changed_since = any((checkout / path).stat().st_mtime > built_at for path in (head_log, *sources))
    return None if has_changed_since else BuildOrigin(checkout, git(checkout, "rev-parse", "HEAD"), built_at)


def git(checkout: Path, *arguments: str) -> str:
    return subprocess.run(["git", "-C", str(checkout), *arguments], check=True, capture_output=True, text=True).stdout.strip()


def taking_turns(builds: Sequence[Build], run_count: int) -> Iterator[Build]:
    """Each build once per run, so that machine load hits all alike."""
    for run in range(run_count):
        print(f"Run {run + 1} of {run_count}, machine load {os.getloadavg()[0]:.1f}", flush=True)
        # So that no build always comes first
        yield from builds if run % 2 == 0 else reversed(builds)


@contextmanager
def recording_under(build: Build, instance: Instance) -> Iterator[None]:
    """Record the block's results under the commit of *build*; where that is not certain they are dropped with a note."""
    # Again: another build may have taken its place during the run
    if build.origin is None or build.origin != origin_of(build.folder):
        print(f"  Not recorded: {build.label}, whose commit is not certain")
        yield
        return
    start_recording("bench", instance, build.origin.checkout)
    try:
        yield
    finally:
        stop_recording()


class BuildFiles(UiFiles):
    """One static export, with the headers production sends."""

    def __init__(self, folder: Path) -> None:
        StaticFiles.__init__(self, directory=folder, html=True)


@contextmanager
def served(folder: Path, backend_url: str) -> Iterator[ServedBuild]:
    """Serve a build and the backend as one origin, as production does."""
    listener = socket.create_server(("127.0.0.1", 0))
    app = build_app(folder, backend_url)
    server = uvicorn.Server(uvicorn.Config(app, log_level="error", timeout_graceful_shutdown=1))
    thread = Thread(target=server.run, args=([listener],), daemon=True)
    thread.start()
    try:
        yield ServedBuild(f"http://{PAGE_HOST}:{listener.getsockname()[1]}", app)
    finally:
        server.should_exit = True
        thread.join()


def build_app(folder: Path, backend_url: str) -> Starlette:
    @asynccontextmanager
    async def lifespan(app: Starlette) -> AsyncIterator[None]:
        async with httpx.AsyncClient(base_url=backend_url, timeout=httpx.Timeout(10, read=None)) as client:
            app.state.backend = client
            app.state.loop = asyncio.get_running_loop()
            yield

    routes = [
        Route("/api/{path:path}", forward_request, methods=METHODS),
        WebSocketRoute("/api/{path:path}", forward_websocket),
        Mount("/", BuildFiles(folder)),
    ]
    app = Starlette(routes=routes, lifespan=lifespan)
    app.state.unanswered_count = 0
    app.state.websockets = {}
    return app


async def forward_request(request: Request) -> Response:
    state = request.app.state
    backend: httpx.AsyncClient = state.backend
    content = await request.body() or None
    upstream = backend.build_request(request.method, api_target(request), headers=api_headers(request, backend), content=content)
    state.unanswered_count += 1
    try:
        return streaming_response(await backend.send(upstream, stream=True))
    finally:
        state.unanswered_count -= 1


async def forward_websocket(websocket: WebSocket) -> None:
    backend: httpx.AsyncClient = websocket.app.state.backend
    headers = [(name, value) for name, value in api_headers(websocket, backend) if name not in WEBSOCKET_HANDSHAKE_HEADERS]
    url = f"ws://{backend.base_url.netloc.decode()}{api_target(websocket)}"
    upstream = await connect_websocket(url, additional_headers=headers, max_size=None)
    websockets: dict[str, WebSocket] = websocket.app.state.websockets
    websockets[websocket.url.path] = websocket
    try:
        await relay_websocket(websocket, upstream)
    finally:
        # A reconnected page may have put a newer one in its place
        if websockets.get(websocket.url.path) is websocket:
            del websockets[websocket.url.path]


def api_target(connection: Request | WebSocket) -> str:
    query = connection.url.query
    return f"{connection.url.path}?{query}" if query else connection.url.path


def api_headers(connection: Request | WebSocket, backend: httpx.AsyncClient) -> list[tuple[str, str]]:
    """The browser's headers, as if the page had the backend's own origin: it refuses others."""
    headers = forwardable_headers(connection.headers.items(), REPLACED_HEADERS)
    own_origin = f"{backend.base_url.scheme}://{backend.base_url.netloc.decode()}"
    return [*headers, ("origin", own_origin)] if "origin" in connection.headers else headers
