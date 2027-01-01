"""Measures how long the drawing canvas keeps a user waiting: opening, drawing, editing and moving it, on desktop and phone.

Compared are static exports of the frontend, made by `npm --prefix src/frontend run build`. Each `--build` is served at an
address of its own, which hands `/api` on to the measured backend, and driven with real input in one headless browser of
desktop and one of phone size. The builds take turns run by run, after a first run that is not counted, since it finds
nothing cached. `--trace` adds another uncounted run, whose traces it keeps.

Times come from the browser's trace and end when the picture is on screen, painting on the GPU included:

  open              click on the canvas in the sidebar, until its ink and notes are shown; the sidebar
                    lies over the left of the canvas then, and is closed before the gestures
  open.files        the same click, until its picture and its PDF page are shown too
  phone_open        the same two on the phone, by a tap in its list of canvases; it shows a PDF as a tile, without a page
  draw.release      release of a pen stroke, until the next picture
  undo              key press that takes back a stroke, until the next picture
  select.release    release that finishes a lasso, until the next picture; its other figures are of the selection's drag
  *.drop            release of what was dragged, a text note or the selection, until the next picture
  *.settle          longest frame after the last move until a second after the release, such as the one in which the canvas is
                    laid out anew; 0 only without a frame
  *.frame           mean time between two pictures while the pointer moves
  *.longest_frame   longest time without a new picture, from the press on
  *.blocked         what the frames took beyond 50 ms each, added up

Needs: the `agent-browser` command and a running backend on this machine. An action without its effect ends the run. The
project, canvases and mounted folder it makes are removed after the run, also after a failure or Ctrl-C.

Results are recorded under the commit of their build. Those of a build that may hold other code than the present commit of
its checkout, as any from a worktree with a plain copy of a submodule, or that lies outside of one's `src/frontend/out`, are
only printed.
"""

import argparse
from collections import defaultdict
from collections.abc import AsyncIterator, Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack, asynccontextmanager, contextmanager
from dataclasses import dataclass
from itertools import count, pairwise
import json
import math
import os
from pathlib import Path
from random import Random
import socket
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from time import monotonic, sleep
from typing import Any, NamedTuple, TypedDict
from uuid import uuid4
import zlib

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
from websockets.sync.client import connect as connect_devtools

from perf.bench.common import REPOSITORY, Backend, backend_parser, chosen_backend, percentile
from perf.bench.page import DESKTOP_SIZE, PHONE_SIZE, Page, mount, restore_settings, show_in_sidebar
from perf.recorder import record, start_recording, stop_recording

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
PAGE_HOST = "canvas-benchmark.localhost"
REPLACED_HEADERS = frozenset({"host", "origin", "content-length"})
# The WebSocket client writes these itself
WEBSOCKET_HANDSHAKE_HEADERS = frozenset(
    {"sec-websocket-key", "sec-websocket-version", "sec-websocket-extensions", "sec-websocket-protocol"}
)

SEED = 7
# Sizes are in canvas units, of which a window shows two per pixel at first. The first section is taller than that view:
# two fifths of its ink lie above it, its diagram and two of its three notes below. Its files and first note are in view
SECTION_COUNTS = {"realistic": 1, "large": 5}
SECTION_ORIGIN = (-500, -1400)
SECTION_WIDTH, SECTION_HEIGHT = 1100, 2900
SECTION_PLACES = ((0, 0), (1, 0), (0, 1), (1, 1), (-1, 0))
PARAGRAPH_ROWS, PARAGRAPHS_PER_ROW = 5, 2
PARAGRAPH_WIDTH, PARAGRAPH_HEIGHT = 410, 300
LINES_PER_PARAGRAPH, WORDS_PER_LINE = 5, 3
LINE_HEIGHT, WORD_DISTANCE, WORD_WIDTH = 54, 133, 108
PEN_COLORS = ("#000000", "#dc2626", "#16a34a", "#2563eb")
HIGHLIGHT_COLORS = ("#4ade80", "#facc15", "#f472b6", "#60a5fa")
NOTE_TEXT = "## Results\n\n- **Measure** first, then change\n- Keep `p50` and `p95`\n\n$$E = mc^2$$"

REST_SECONDS = 1
EFFECT_TIMEOUT_SECONDS = 50
MOVE_INTERVAL_SECONDS = 0.008
MOVE_COUNT = 75
PAN_STEP_PX = (-5, -2)
PHONE_PAN_STEP_PX = (-1, 2)
DRAG_STEP_PX = (3, -2)
MOVE_TOLERANCE_PX = 3
# What a pinch on a trackpad sends: all steps together show the canvas at two fifths of its size
ZOOM_OUT_WHEEL_PX = 1.25
MAX_ZOOMED_SHARE = 0.5
# Frames of a glide overlap; the canvas waits longer than this before it is laid out anew, also after a slow frame
REST_AFTER_ZOOM_MS = 50
# Fewer than the lasso and the eraser reach
MIN_CHANGED_STROKES = 20
BLOCKING_FRAME_MS = 50

# Each gesture the benchmark makes sends the page at least one of these
INPUT_EVENT_TYPES = frozenset({"pointerdown", "pointermove", "keydown", "wheel"})
MEASURED_CATEGORIES = ("devtools.timeline", "blink.user_timing")
TRACED_CATEGORIES = (
    *MEASURED_CATEGORIES, "disabled-by-default-devtools.timeline", "disabled-by-default-devtools.timeline.frame",
    "disabled-by-default-v8.cpu_profiler", "v8.execute", "loading",
)
UNDO_KEY = "Control+z"
# How DevTools names a held Ctrl key
CTRL_MODIFIER = 2
PHONE_CANVAS_LINK = "main a"
TOOL_MENU = '[role="menu"][aria-label="Drawing tools"]'
NOTE = '[data-canvas-editor] [class~="group/text"]:has(h2)'
SIDEBAR_BUTTON = 'nav[aria-label="Workspace"] button'
CANVASES_BUTTON = f'{SIDEBAR_BUTTON}[aria-label="Canvases"]'
CONTENT_MARK, FILES_MARK = "canvas-benchmark:content", "canvas-benchmark:files"
# Fewer than the opened canvas shows of its ink, more than there are icons around it
MIN_INK_PATHS = 100
# Marks the trace once the content is in the page, so the frame of the mark paints it
MARK_CONTENT = """window.canvasFilesShown = new Promise((resolve, reject) => {
  setTimeout(() => reject(new Error('The canvas did not show its content')), %(timeout_ms)d)
  let isContentShown = false
  let isImageLoaded = false
  const check = () => {
    const canvas = document.querySelector('%(canvas)s')
    if (!canvas) return
    if (!isContentShown) {
      const inkPaths = canvas.querySelectorAll('svg:not([aria-label="Map of the canvas"]) path')
      isContentShown = inkPaths.length >= %(min_ink_paths)d && canvas.querySelector('h2') !== null
      if (!isContentShown) return
      performance.mark('%(content)s')
    }
    // A page of a PDF stays hidden until it is drawn
    const pdfPages = [...canvas.querySelectorAll('.react-pdf__Page__canvas')]
    const isPdfDrawn = !%(has_pdf_page)s || pdfPages.some((page) => page.style.visibility !== 'hidden')
    if (!isImageLoaded || !isPdfDrawn) return
    performance.mark('%(files)s')
    observer.disconnect()
    resolve()
  }
  const observer = new MutationObserver(check)
  observer.observe(document, { subtree: true, childList: true, attributes: true, attributeFilter: ['style'] })
  document.addEventListener('load', ({ target }) => {
    if (!target.matches('%(canvas)s :is(image, img)')) return
    isImageLoaded = true
    check()
  }, true)
}); undefined"""

type JsonObject = dict[str, object]
type Point = tuple[float, float]
type Figures = dict[str, float]


class MeasurementError(RuntimeError):
    """An action did not have its effect, or the trace does not show it."""


class TraceEvent(TypedDict):
    name: str
    ph: str
    ts: float
    pid: int
    args: dict[str, Any]


class Screen(NamedTuple):
    """A kind of device and how its page shows a canvas."""

    size: tuple[int, int]
    pixel_ratio: int
    # Selectors of the canvas and of the area in it that takes the gestures
    canvas: str
    surface: str
    has_pdf_page: bool

    def mark_content(self) -> str:
        return MARK_CONTENT % {
            "timeout_ms": EFFECT_TIMEOUT_SECONDS * 1000, "min_ink_paths": MIN_INK_PATHS, "content": CONTENT_MARK,
            "files": FILES_MARK, "canvas": self.canvas, "has_pdf_page": json.dumps(self.has_pdf_page),
        }


DESKTOP = Screen(DESKTOP_SIZE, 1, "[data-canvas-editor]", '[data-canvas-editor] [tabindex="0"]', has_pdf_page=True)
PHONE = Screen(PHONE_SIZE, 3, "main .touch-none", "main .touch-none", has_pdf_page=False)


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


@dataclass(frozen=True)
class Sample:
    """The canvases the run made for itself in the measured instance, and what they held at first."""

    project: str
    contents: Mapping[str, str]

    def title(self, canvas: str) -> str:
        return f"{canvas}-{self.project}"

    def key(self, canvas: str) -> str:
        return f"project/{self.project}/document/{self.title(canvas)}.canvas"


@dataclass(frozen=True)
class RunResults:
    """The figures of the counted runs, by the label of the build and then by their name."""

    samples: Mapping[str, Mapping[str, list[float]]]
    browsers: Sequence[str]
    is_painted_on_gpu: bool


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

    def frame_of_mark(self, name: str) -> Shown:
        marks = [event for event in self._events if event["name"] == name]
        if not marks:
            raise MeasurementError(f"The trace holds no mark {name}")
        return self._frame_during(marks[0])

    def frame_of_last(self, kind: str) -> Shown:
        """The frame that shows the last input of *kind*, which may be a move: `inputs` holds none of those."""
        return self._frame_during(self._dispatches(kind)[-1])

    def first_dispatch(self, kind: str) -> float:
        """When the page's script was first told of an input of *kind*."""
        return self._dispatches(kind)[0]["ts"] / 1000

    def _dispatches(self, kind: str) -> list[TraceEvent]:
        dispatches = [event for event in self._named("EventDispatch", "X") if event["args"]["data"]["type"] == kind]
        if not dispatches:
            raise MeasurementError(f"The page got no {kind}")
        return dispatches

    def _frame_during(self, event: TraceEvent) -> Shown:
        # The latest that had begun: an earlier one may only still wait for its picture
        return max(frame for frame in self.frames() if frame.began <= event["ts"] / 1000)

    def _named(self, name: str, phase: str) -> list[TraceEvent]:
        return [event for event in self._events if event["name"] == name and event["ph"] == phase]


class DevTools:
    """A second line to the tab of a `Page`: input at the pace of a hand, scripts and traces."""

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

    def drag(self, points: Sequence[Point], *, pointer: str, hold_seconds: float = 0) -> None:
        """Press at the first point, move through the others at the pace of a hand and release at the last."""
        self._point("mouseMoved", points[0], pointerType=pointer)
        sleep(REST_SECONDS)
        held = {"pointerType": pointer, "button": "left", "clickCount": 1, "force": 0.5}
        self._point("mousePressed", points[0], buttons=1, **held)
        for point in at_pace_of_hand(points[1:]):
            self._point("mouseMoved", point, buttons=1, **held)
        sleep(hold_seconds)
        self._point("mouseReleased", points[-1], **held)

    def tap(self, point: Point) -> None:
        self._touch("touchStart", point)
        self._touch("touchEnd")

    def swipe(self, points: Sequence[Point]) -> None:
        """Move one finger through *points* at the pace of a hand."""
        self._touch("touchStart", points[0])
        for point in at_pace_of_hand(points[1:]):
            self._touch("touchMove", point)
        self._touch("touchEnd")

    def pinch_out_of(self, point: Point) -> None:
        """Zoom out at *point* with two fingers on a trackpad, which the browser reports as a wheel with Ctrl."""
        self._point("mouseMoved", point)
        sleep(REST_SECONDS)
        for _ in at_pace_of_hand([point] * MOVE_COUNT):
            self._point("mouseWheel", point, deltaX=0, deltaY=ZOOM_OUT_WHEEL_PX, modifiers=CTRL_MODIFIER)

    def _point(self, kind: str, point: Point, **parameters: object) -> None:
        self.send("Input.dispatchMouseEvent", type=kind, x=point[0], y=point[1], **parameters)

    def _touch(self, kind: str, *fingers: Point) -> None:
        self.send("Input.dispatchTouchEvent", type=kind, touchPoints=[{"x": x, "y": y} for x, y in fingers])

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


def at_pace_of_hand(points: Sequence[Point]) -> Iterator[Point]:
    """Each point when it is due after the one before."""
    started_at = monotonic()
    for number, point in enumerate(points, 1):
        sleep(max(0, started_at + number * MOVE_INTERVAL_SECONDS - monotonic()))
        yield point


class Browser(NamedTuple):
    screen: Screen
    page: Page
    devtools: DevTools


@dataclass(frozen=True)
class OpenCanvas:
    """One canvas of one build in a browser."""

    screen: Screen
    page: Page
    devtools: DevTools
    backend: Backend
    sample: Sample
    name: str
    # Begins the names of the full traces to keep; None: traces only what the figures need and keeps nothing
    trace_prefix: str | None

    @contextmanager
    def tracing(self, action: str) -> Iterator[list[TraceEvent]]:
        categories = TRACED_CATEGORIES if self.trace_prefix else MEASURED_CATEGORIES
        with self.devtools.tracing(categories) as events:
            yield events
            # For the last picture and what follows it, such as the echo of a stroke from the server
            sleep(REST_SECONDS)
        if self.trace_prefix:
            Path(f"{self.trace_prefix}-{self.name}-{action}.json").write_text(json.dumps({"traceEvents": events}))

    def center(self) -> Point:
        """The middle of the canvas, in px of the window."""
        box = self.box(self.screen.surface)
        return round(box["x"] + box["width"] / 2), round(box["y"] + box["height"] / 2)

    def choose_tool(self, name: str) -> None:
        """Take a tool from the menu, and wait until the closed menu has faded out."""
        self.page.click('button[aria-label="Drawing tools"]')
        self.page.click(f'{TOOL_MENU} [role="menuitemradio"]', name)
        self.page.wait_until(f"!document.querySelector('{TOOL_MENU}')")

    def box(self, selector: str) -> dict[str, float]:
        box = self.devtools.evaluate(f"JSON.stringify(document.querySelector({json.dumps(selector)}).getBoundingClientRect())")
        return json.loads(str(box))

    @contextmanager
    def moving_note(self, step_px: Point) -> Iterator[None]:
        """The block has to move the first note by *step_px* for each move of the pointer."""
        before = self.box(f"{self.screen.canvas} h2")
        yield
        after = self.box(f"{self.screen.canvas} h2")
        moved = after["x"] - before["x"], after["y"] - before["y"]
        expected = [MOVE_COUNT * px for px in step_px]
        if not all(math.isclose(*pair, abs_tol=MOVE_TOLERANCE_PX) for pair in zip(moved, expected, strict=True)):
            raise MeasurementError(f"The gesture moved the note by {moved} px instead of {expected}")

    def stored_entities(self) -> Mapping[str, JsonObject]:
        """All that lies on the canvas as the backend holds it, by id."""
        document = self.backend.request("GET", f"/api/canvases/{self.sample.key(self.name)}").json()["document"]
        collections = [value for value in document.values() if isinstance(value, list)]
        return {entity["id"]: entity for collection in collections for entity in collection}

    @contextmanager
    def taken_back(self, *, min_changed: int) -> Iterator[None]:
        """The block has to change at least *min_changed* entities in one undo step, which is taken back after it."""
        before = self.stored_entities()
        yield
        self._wait_until_stored(lambda stored: changed_count(before, stored) >= min_changed, f"{min_changed} changes")
        self.page.press(UNDO_KEY)
        self._wait_until_stored(lambda stored: stored == before, "the canvas as it was before")

    def _wait_until_stored(self, is_expected: Callable[[Mapping[str, JsonObject]], bool], expected: str) -> None:
        deadline = monotonic() + EFFECT_TIMEOUT_SECONDS
        while not is_expected(self.stored_entities()):
            if monotonic() > deadline:
                raise MeasurementError(f"The backend did not get {expected}")
            sleep(0.1)


def changed_count(before: Mapping[str, JsonObject], after: Mapping[str, JsonObject]) -> int:
    return sum(before.get(entity_id) != after.get(entity_id) for entity_id in before.keys() | after.keys())


def main() -> None:
    parser = backend_parser(__doc__, runs=10)
    parser.add_argument(
        "--build", type=build_argument, action="append", dest="builds", metavar="LABEL=FOLDER",
        help=f"a static export of the frontend, repeatable (default: {BUILD_FOLDER} of the checkout this runs from)",
    )
    parser.add_argument("--action", choices=ACTIONS, action="append", dest="actions", help="only this one, repeatable")
    parser.add_argument("--canvas", choices=SECTION_COUNTS, action="append", dest="canvases", help="only this one, repeatable")
    parser.add_argument(
        "--trace", type=Path, metavar="FOLDER",
        help="also keep a browser trace per build, canvas and action there, from one more run that is not counted",
    )
    arguments = parser.parse_args()
    builds: list[Build] = arguments.builds or [default_build(parser)]
    if len({build.label for build in builds}) < len(builds):
        parser.error("each --build needs a label of its own")
    backend = chosen_backend(parser, arguments)
    actions = [action for action in ACTIONS if action in (arguments.actions or ACTIONS)]

    started_at = monotonic()
    load_before = os.getloadavg()[0]
    with sample_content(backend, arguments.canvases or list(SECTION_COUNTS)) as sample:
        results = run_all(backend, sample, builds, actions, arguments.runs, arguments.trace)
    print_table(results, arguments.runs)
    print(f"  Machine load {load_before:.1f} before, {os.getloadavg()[0]:.1f} after, {monotonic() - started_at:.0f} s in all")
    for browser in results.browsers:
        print(f"  {browser}")
    for build in builds:
        record_results(build, results, backend)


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


def run_all(
    backend: Backend, sample: Sample, builds: Sequence[Build], actions: Sequence[str], run_count: int, trace_folder: Path | None
) -> RunResults:
    samples: dict[str, dict[str, list[float]]] = {build.label: defaultdict(list) for build in builds}
    with ExitStack() as cleanup:
        servers = {build.label: cleanup.enter_context(served(build.folder, backend.url)) for build in builds}
        screens = [screen for screen, its_actions in SCREEN_ACTIONS.items() if set(actions) & its_actions.keys()]
        browsers = [open_browser(cleanup, screen, servers[builds[0].label].url) for screen in screens]
        descriptions = [browser.devtools.describe_browser() for browser in browsers]
        results = RunResults(samples, descriptions, browsers[0].devtools.is_painting_on_gpu())

        def measure(build: Build, trace_prefix: str | None = None) -> Figures:
            canvases = [OpenCanvas(*browser, backend, sample, name, trace_prefix) for name in sample.contents for browser in browsers]
            measured = [(canvas.name, measure_canvas(canvas, servers[build.label], actions)) for canvas in canvases]
            return {f"{canvas_name}.{name}": ms for canvas_name, figures in measured for name, ms in figures.items()}

        print("Run that is not counted", flush=True)
        for build in builds:
            measure(build)
        if trace_folder:
            print(f"Run for the traces in {trace_folder}", flush=True)
            trace_folder.mkdir(parents=True, exist_ok=True)
            for build in builds:
                measure(build, str(trace_folder / build.label))
        for run in range(run_count):
            print(f"Run {run + 1} of {run_count}, machine load {os.getloadavg()[0]:.1f}", flush=True)
            # So that no build always comes first
            for build in builds if run % 2 == 0 else reversed(builds):
                for name, ms in measure(build).items():
                    samples[build.label][name].append(ms)
    return results


def open_browser(cleanup: ExitStack, screen: Screen, url: str) -> Browser:
    page = cleanup.enter_context(Page("", screen.size, screen.pixel_ratio))
    page.open(url)
    return Browser(screen, page, DevTools(cleanup.enter_context(connect_devtools(page.devtools_url(), max_size=None)), url))


def measure_canvas(canvas: OpenCanvas, server: ServedBuild, actions: Sequence[str]) -> Figures:
    """Go through those of *actions* that belong to the canvas's screen, in a newly loaded app."""
    if canvas.screen is PHONE:
        return measure_on_phone(canvas, server, actions)
    return measure_on_desktop(canvas, server, actions)


def measure_on_phone(canvas: OpenCanvas, server: ServedBuild, actions: Sequence[str]) -> Figures:
    canvas.page.open(f"{server.url}/m/canvases")
    canvas.page.wait_for(PHONE_CANVAS_LINK, canvas.sample.title(canvas.name))
    server.wait_until_quiet()
    figures: Figures = {}
    if "phone_open" in actions:
        figures |= measure_phone_open(canvas)
    else:
        open_from_phone_list(canvas)
    if "phone_pan" in actions:
        # Just after a large canvas opened, the browser still takes a swipe as its own scrolling
        sleep(REST_SECONDS)
        figures |= measure_phone_pan(canvas)
    canvas.page.leave()
    return figures


def measure_on_desktop(canvas: OpenCanvas, server: ServedBuild, actions: Sequence[str]) -> Figures:
    """Each action finds the canvas and the view as they were at first; afterwards the canvas is put back."""
    page, sample = canvas.page, canvas.sample
    page.open(server.url)
    page.wait_for('[aria-label="Open sidebar"], [aria-label="Close sidebar"]')
    show_in_sidebar(page, sample.project)
    page.wait_for(CANVASES_BUTTON)
    # The browser keeps the choice, and a second click would take it back
    if canvas.devtools.evaluate(f"document.querySelector('{CANVASES_BUTTON}').ariaPressed") == "false":
        page.click(CANVASES_BUTTON)
    page.wait_for(SIDEBAR_BUTTON, sample.title(canvas.name))
    server.wait_until_quiet()
    figures: Figures = {}
    if "open" in actions:
        figures |= measure_open(canvas)
    else:
        open_from_sidebar(canvas)
    # The canvas takes the whole window, as for writing on it
    page.click_label("Close sidebar")
    sleep(REST_SECONDS)
    for action in actions:
        if action != "open" and action in DESKTOP_ACTIONS:
            figures |= DESKTOP_ACTIONS[action](canvas)
    page.leave()
    write_canvas(canvas.backend, sample, canvas.name)
    return figures


def measure_open(canvas: OpenCanvas) -> Figures:
    with canvas.tracing("open") as events:
        open_from_sidebar(canvas)
    return opening_figures("open", Trace(events))


def open_from_sidebar(canvas: OpenCanvas) -> None:
    canvas.devtools.evaluate(canvas.screen.mark_content())
    canvas.page.click(SIDEBAR_BUTTON, canvas.sample.title(canvas.name))
    canvas.devtools.evaluate("window.canvasFilesShown")


def measure_phone_open(canvas: OpenCanvas) -> Figures:
    with canvas.tracing("phone_open") as events:
        open_from_phone_list(canvas)
    return opening_figures("phone_open", Trace(events))


def open_from_phone_list(canvas: OpenCanvas) -> None:
    canvas.devtools.evaluate(canvas.screen.mark_content())
    canvas.devtools.tap(canvas.page.center_of(PHONE_CANVAS_LINK, canvas.sample.title(canvas.name)))
    canvas.devtools.evaluate("window.canvasFilesShown")


def opening_figures(action: str, trace: Trace) -> Figures:
    clicked_at = trace.inputs("click")[-1].began
    return {
        action: trace.frame_of_mark(CONTENT_MARK).shown - clicked_at,
        f"{action}.files": trace.frame_of_mark(FILES_MARK).shown - clicked_at,
    }


def measure_draw(canvas: OpenCanvas) -> Figures:
    with canvas.taken_back(min_changed=1), canvas.tracing("draw") as events:
        draw_wave(canvas)
    trace = Trace(events)
    return {"draw.release": trace.inputs("pointerup")[-1].ms, **gesture_figures("draw", trace)}


def draw_wave(canvas: OpenCanvas) -> None:
    """Write a wave over the ink with the pen."""
    x, y = canvas.center()
    points = [(x - 250 + 4 * move, y - 150 + round(20 * math.sin(move / 4))) for move in range(MOVE_COUNT + 1)]
    canvas.devtools.drag(points, pointer="pen")


def measure_undo(canvas: OpenCanvas) -> Figures:
    """Take back a stroke the backend already has."""
    with canvas.tracing("undo") as events, canvas.taken_back(min_changed=1):
        draw_wave(canvas)
    return {"undo": Trace(events).inputs("keydown")[-1].ms}


def measure_erase(canvas: OpenCanvas) -> Figures:
    """Scrub over the ink with the pen as eraser."""
    x, y = canvas.center()
    points = [(x - 250 + 4 * move, y - 200 + round(120 * math.sin(move / 5))) for move in range(MOVE_COUNT + 1)]
    canvas.choose_tool("Eraser")
    with canvas.taken_back(min_changed=MIN_CHANGED_STROKES), canvas.tracing("erase") as events:
        canvas.devtools.drag(points, pointer="pen")
    canvas.page.click_label("Put away Eraser")
    return gesture_figures("erase", Trace(events))


def measure_drag(canvas: OpenCanvas) -> Figures:
    """Drag the first note by the band at its top."""
    note = canvas.box(NOTE)
    grip = round(note["x"] + note["width"] / 2), round(note["y"] + 3)
    with canvas.taken_back(min_changed=1), canvas.moving_note(DRAG_STEP_PX), canvas.tracing("drag") as events:
        canvas.devtools.drag(line_from(grip, DRAG_STEP_PX), pointer="mouse")
    trace = Trace(events)
    return {"drag.drop": trace.inputs("pointerup")[-1].ms, **gesture_figures("drag", trace)}


def measure_select(canvas: OpenCanvas) -> Figures:
    """Draw a lasso around much of the ink in view with the pen, and drag what it caught."""
    x, y = canvas.center()
    turns = [2 * math.pi * move / MOVE_COUNT for move in range(MOVE_COUNT + 1)]
    lasso = [(x - 50 + round(180 * math.cos(turn)), y - 200 + round(150 * math.sin(turn))) for turn in turns]
    canvas.choose_tool("Lasso")
    with canvas.taken_back(min_changed=MIN_CHANGED_STROKES), canvas.tracing("select") as events:
        canvas.devtools.drag(lasso, pointer="pen")
        canvas.devtools.drag(line_from((x - 50, y - 200), DRAG_STEP_PX), pointer="pen")
    trace = Trace(events)
    # The trace may begin with the click that chose the lasso
    lasso_release, drop = trace.inputs("pointerup")[-2:]
    return {"select.release": lasso_release.ms, "select.drop": drop.ms, **gesture_figures("select", trace)}


def measure_pan(canvas: OpenCanvas) -> Figures:
    """Drag the canvas by its background with the mouse, and hold it until it was laid out anew."""
    x, y = canvas.center()
    points = line_from((x, y - 150), PAN_STEP_PX)
    with canvas.moving_note(PAN_STEP_PX), canvas.tracing("pan") as events:
        canvas.devtools.drag(points, pointer="mouse", hold_seconds=REST_SECONDS)
    # Held at its end too, else the canvas would coast on
    canvas.devtools.drag(points[::-1], pointer="mouse", hold_seconds=REST_SECONDS)
    return gesture_figures("pan", Trace(events))


def measure_zoom(canvas: OpenCanvas) -> Figures:
    """Zoom out until nearly all of a section is in view. The view stays there."""
    picture = f"{canvas.screen.canvas} image"
    width_before = canvas.box(picture)["width"]
    with canvas.tracing("zoom") as events:
        canvas.devtools.pinch_out_of(canvas.center())
    zoomed_share = canvas.box(picture)["width"] / width_before
    if zoomed_share > MAX_ZOOMED_SHARE:
        raise MeasurementError(f"Zooming out shows the canvas at {zoomed_share:.0%} of its size")
    trace = Trace(events)
    # The view glides on for some frames after the last input
    last_input = trace.frame_of_last("wheel")
    frames = [frame for frame in trace.frames() if frame.shown >= last_input.shown]
    came_to_rest = (frame.shown for frame, later in pairwise(frames) if later.began - frame.shown > REST_AFTER_ZOOM_MS)
    return frame_figures("zoom", trace, trace.first_dispatch("wheel"), next(came_to_rest, frames[-1].shown))


def measure_phone_pan(canvas: OpenCanvas) -> Figures:
    x, y = canvas.center()
    with canvas.moving_note(PHONE_PAN_STEP_PX), canvas.tracing("phone_pan") as events:
        canvas.devtools.swipe(line_from((x, y - 150), PHONE_PAN_STEP_PX))
    return gesture_figures("phone_pan", Trace(events))


def line_from(start: Point, step_px: Point) -> list[Point]:
    return [(start[0] + step_px[0] * move, start[1] + step_px[1] * move) for move in range(MOVE_COUNT + 1)]


def gesture_figures(action: str, trace: Trace) -> Figures:
    """How steadily new pictures came from the last press until the pointer's last move, and the longest frame after it."""
    return frame_figures(action, trace, trace.inputs("pointerdown")[-1].began, trace.frame_of_last("pointermove").shown)


def frame_figures(action: str, trace: Trace, began_at: float, last_shown: float) -> Figures:
    frames = trace.frames()
    pictures = [frame.shown for frame in frames if began_at < frame.shown <= last_shown]
    if len(pictures) < 2:
        raise MeasurementError(f"The {action} gesture showed {len(pictures)} pictures")
    waits = [later - earlier for earlier, later in pairwise([began_at, *pictures])]
    return {
        f"{action}.frame": (pictures[-1] - pictures[0]) / (len(pictures) - 1),
        f"{action}.longest_frame": max(waits),
        f"{action}.blocked": sum(max(0, wait - BLOCKING_FRAME_MS) for wait in waits),
        # Up to the end of the trace, so that work put off to the release or later shows too
        f"{action}.settle": max((frame.ms for frame in frames if frame.shown > last_shown), default=0),
    }


type Actions = dict[str, Callable[[OpenCanvas], Figures]]
# In the order they run in: zooming comes last, as it does not put the view back
DESKTOP_ACTIONS: Actions = {
    "open": measure_open, "draw": measure_draw, "undo": measure_undo, "select": measure_select, "drag": measure_drag,
    "erase": measure_erase, "pan": measure_pan, "zoom": measure_zoom,
}
PHONE_ACTIONS: Actions = {"phone_open": measure_phone_open, "phone_pan": measure_phone_pan}
SCREEN_ACTIONS = {DESKTOP: DESKTOP_ACTIONS, PHONE: PHONE_ACTIONS}
ACTIONS = DESKTOP_ACTIONS | PHONE_ACTIONS


def print_table(results: RunResults, run_count: int) -> None:
    print(f"\nbench.canvas: p50 and p95 in ms of {run_count} runs per build")
    names = list(next(iter(results.samples.values())))
    width = max(map(len, names))
    print(f"  {'':{width}}" + "".join(f"  {label[:16]:>16}" for label in results.samples))
    for name in names:
        samples_per_build = [by_name[name] for by_name in results.samples.values()]
        columns = [f"  {percentile(samples, 50):8.1f}{percentile(samples, 95):8.1f}" for samples in samples_per_build]
        print(f"  {name:{width}}{''.join(columns)}")


def record_results(build: Build, results: RunResults, backend: Backend) -> None:
    # Again: another build may have taken its place during the run
    if build.origin is None or build.origin != origin_of(build.folder):
        print(f"  Not recorded: {build.label}, whose commit is not certain")
        return
    start_recording("bench", backend.instance, build.origin.checkout)
    for name, samples in results.samples[build.label].items():
        for run, ms in enumerate(samples, 1):
            record("bench.canvas", name, ms=ms, detail={"run": run, "gpu": results.is_painted_on_gpu})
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
            yield

    routes = [
        Route("/api/{path:path}", forward_request, methods=METHODS),
        WebSocketRoute("/api/{path:path}", forward_websocket),
        Mount("/", BuildFiles(folder)),
    ]
    app = Starlette(routes=routes, lifespan=lifespan)
    app.state.unanswered_count = 0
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
    await relay_websocket(websocket, await connect_websocket(url, additional_headers=headers, max_size=None))


def api_target(connection: Request | WebSocket) -> str:
    query = connection.url.query
    return f"{connection.url.path}?{query}" if query else connection.url.path


def api_headers(connection: Request | WebSocket, backend: httpx.AsyncClient) -> list[tuple[str, str]]:
    """The browser's headers, as if the page had the backend's own origin: it refuses others."""
    headers = forwardable_headers(connection.headers.items(), REPLACED_HEADERS)
    own_origin = f"{backend.base_url.scheme}://{backend.base_url.netloc.decode()}"
    return [*headers, ("origin", own_origin)] if "origin" in connection.headers else headers


@contextmanager
def sample_content(backend: Backend, canvases: Sequence[str]) -> Iterator[Sample]:
    """Make the canvases the run opens and writes on, and take all of it away again."""
    settings = backend.request("GET", "/api/settings").json()
    with ExitStack() as cleanup:
        cleanup.callback(restore_settings, backend, settings)
        # Its name shows in the sidebar while the run lasts
        folder = Path(cleanup.enter_context(TemporaryDirectory(prefix="canvas-benchmark-")))
        picture, report = folder / "picture.png", folder / "report.pdf"
        picture.write_bytes(picture_png())
        report.write_bytes(report_pdf())
        mount(backend, folder, cleanup)
        project = f"canvas-benchmark-{uuid4().hex[:8]}"
        backend.request("POST", "/api/projects", body={"name": project})
        cleanup.callback(backend.request, "DELETE", f"/api/projects/{project}")
        contents = {name: json.dumps(sample_canvas(SECTION_COUNTS[name], picture, report)) for name in canvases}
        sample = Sample(project, contents)
        for name in canvases:
            write_canvas(backend, sample, name)
        yield sample


def write_canvas(backend: Backend, sample: Sample, canvas: str) -> None:
    body = {"slug": sample.project, "name": f"{sample.title(canvas)}.canvas", "content": sample.contents[canvas]}
    backend.request("POST", "/api/documents/write", body=body)


def sample_canvas(section_count: int, picture: Path, report: Path) -> JsonObject:
    """A canvas document of *section_count* sections, the same at every call: ink, files and a note, more notes and a diagram."""
    random = Random(SEED)
    collections: dict[str, list[JsonObject]] = defaultdict(list)
    for column, row in SECTION_PLACES[:section_count]:
        left = SECTION_ORIGIN[0] + column * SECTION_WIDTH
        top = SECTION_ORIGIN[1] + row * SECTION_HEIGHT
        for index in range(PARAGRAPH_ROWS * PARAGRAPHS_PER_ROW):
            down, across = divmod(index, PARAGRAPHS_PER_ROW)
            place = left + across * PARAGRAPH_WIDTH, top + down * PARAGRAPH_HEIGHT
            collections["strokes"] += paragraph_strokes(random, place, PEN_COLORS[index % len(PEN_COLORS)])
        top += PARAGRAPH_ROWS * PARAGRAPH_HEIGHT
        collections["frames"].append({"kind": "image", "x": left, "y": top, "width": 480, "path": str(picture)})
        collections["attachments"].append({"kind": "pdf", "x": left + 520, "y": top, "width": 480, "path": str(report)})
        collections["texts"] += [
            {"x": left, "y": top + y, "width": 400, "height": 230, "text": NOTE_TEXT, "color": PEN_COLORS[0], "size": 22}
            for y in (390, 800, 1060)
        ]
        shapes, connections = diagram(left + 520, top + 800, name=f"diagram-{column}-{row}")
        collections["shapes"] += shapes
        collections["connections"] += connections
    for collection, entities in collections.items():
        for index, entity in enumerate(entities):
            entity.setdefault("id", f"{collection}-{index}")
    return {"version": 1, **collections}


def paragraph_strokes(random: Random, place: Point, color: str) -> Iterator[JsonObject]:
    """Lines of cursive words, two of which are highlighted by strokes that overlap."""
    left, top = place
    for line in range(LINES_PER_PARAGRAPH):
        for word in range(WORDS_PER_LINE):
            points = word_points(random, left + word * WORD_DISTANCE, top + line * LINE_HEIGHT)
            yield {"points": points, "color": color, "width": 2}
    middle = top + random.randrange(LINES_PER_PARAGRAPH) * LINE_HEIGHT
    for start in (left, left + 100):
        points = [[start + 12 * step, round(middle + random.uniform(-2, 2), 2), 0.5] for step in range(16)]
        yield {"points": points, "color": random.choice(HIGHLIGHT_COLORS), "width": 16, "highlight": True}


def word_points(random: Random, left: float, middle: float) -> list[list[float]]:
    """The way of the pen through a word: loops of different height, with the pressure of each up- and downstroke."""
    loop_count, points_per_loop = random.randint(4, 7), 9
    point_count = loop_count * points_per_loop
    heights = [random.uniform(7, 18) for _ in range(loop_count)]
    points = []
    for index in range(point_count):
        angle = 2 * math.pi * index / points_per_loop
        x = left + WORD_WIDTH * index / point_count - 5 * math.sin(angle) + random.uniform(-0.4, 0.4)
        y = middle - heights[index // points_per_loop] * math.cos(angle) + random.uniform(-0.4, 0.4)
        points.append([round(x, 2), round(y, 2), round(0.5 + 0.2 * math.sin(angle), 3)])
    return points


def diagram(left: float, top: float, name: str) -> tuple[list[JsonObject], list[JsonObject]]:
    """Four connected steps: their shapes and connections."""
    looks = (("box", "blue"), ("diamond", "orange"), ("ellipse", "green"), ("sticky", "yellow"))
    shapes: list[JsonObject] = [
        {
            "id": f"{name}-{index}", "kind": kind, "x": left + index % 2 * 280, "y": top + index // 2 * 260,
            "width": 200, "height": 130, "text": f"Step {index + 1}", "color": color, "fill": "tint",
        }
        for index, (kind, color) in enumerate(looks)
    ]
    connections: list[JsonObject] = [{"from": start["id"], "to": end["id"], "color": "grey"} for start, end in pairwise(shapes)]
    return shapes, connections


def picture_png(width: int = 1200, height: int = 900) -> bytes:
    """A colour gradient with fine noise, so that it packs as badly as a photo."""
    random = Random(SEED)
    rows = bytearray()
    for y in range(height):
        noise = random.randbytes(width)
        # Each row begins with its filter, 0 for none
        rows.append(0)
        rows += bytes(value for x in range(width) for value in (x * 255 // width, y * 255 // height, 90 + noise[x] // 4))
    eight_bit_rgb = (8, 2, 0, 0, 0)
    chunks = {b"IHDR": struct.pack(">IIBBBBB", width, height, *eight_bit_rgb), b"IDAT": zlib.compress(rows), b"IEND": b""}
    return b"\x89PNG\r\n\x1a\n" + b"".join(
        struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data)) for kind, data in chunks.items()
    )


def report_pdf() -> bytes:
    """One A4 page full of text."""
    lines = "".join(f"({number}. The measured value lies close to the expected one.) Tj T*\n" for number in range(1, 46))
    text = f"BT /F1 11 Tf 60 780 Td 16 TL\n{lines}ET"
    objects = (
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
        f"<< /Length {len(text)} >>\nstream\n{text}\nendstream",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    )
    document, offsets = "%PDF-1.4\n", []
    for number, body in enumerate(objects, 1):
        offsets.append(len(document))
        document += f"{number} 0 obj\n{body}\nendobj\n"
    size = len(objects) + 1
    entries = "".join(f"{offset:010} 00000 n \n" for offset in offsets)
    table = f"xref\n0 {size}\n0000000000 65535 f \n{entries}"
    return f"{document}{table}trailer\n<< /Size {size} /Root 1 0 R >>\nstartxref\n{len(document)}\n%%EOF\n".encode()


if __name__ == "__main__":
    main()
