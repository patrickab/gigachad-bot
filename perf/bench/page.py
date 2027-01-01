"""Measures what a user waits for in the web app: a headless browser goes through it on desktop and phone size.

With `--build`, it first measures typing in static exports of the frontend; `--only typing` measures nothing else.

The run through the page
------------------------
Measured: the page's own records of each interaction, printed as one report per device. The run fails naming each expected
record that did not arrive. `perf.report --browser --instance agent` (`preview` for a preview) shows the records among all
others. Another agent's browser on the same instance at that time counts as part of the run.

Needs: the `agent-browser` command, a running backend on this machine, and a task card on the factory's board of this
repository's main checkout, which is also the board shown in a preview. A preview needs `--page` and `--plans-repo`.
Each round starts and answers three sessions, so it costs a little model use.

Leaves behind: the records. The repository, project, chat and sessions it makes are removed after the run, also after a
failure or Ctrl-C, and changed settings get their value back. A `--plans-repo` other than the main checkout is mounted
last in the sidebar for the run, and stays there afterwards if it was mounted before.

Typing
------
In a session of several hundred messages on desktop, real key presses write into the composer as a hand does (`hand`) and
as a dictation tool does (`burst`), each while the session is idle and while an answer streams into it. The answer is a
script: it reaches the page between the events of its thread socket, the same in every run, and no model is asked. The
builds take turns run by run, after a run that is not counted. Times come from the browser's trace:

  *.p50, *.p95, *.max   from a key press until the picture that shows its character
  *.whole               from the first key press until the picture that shows the whole text

`--cpu-slowdown 4` lets the page compute four times as slowly while it is typed into, as on a weaker or busy machine: where
full speed still keeps up with a burst, this shows the keys queueing up. `--updates-at-once 4` holds the answer's updates
back and sends four at the same moment, as a poor connection delivers them.

An export whose scripts know the event `item.appended` gets the answer's new text alone, any other the whole answer each
time, as its own version of the engine sends it. Needs `agent-browser` and a running backend. Results are recorded as
`bench.page` under the commit of their build, or only printed where that commit is not certain. The session is removed.
"""

import argparse
import base64
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from itertools import count, pairwise
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from typing import NamedTuple
from uuid import uuid4

import httpx
import polars as pl
from websockets.sync.client import connect as connect_devtools

from perf import store
from perf.bench.common import (
    Backend,
    backend_parser,
    chosen_backend,
    default_page_url,
    main_checkout,
    percentile,
    positive_integer,
)
from perf.bench.open_session import SESSIONS_FOLDER
from perf.bench.static_builds import (
    EFFECT_TIMEOUT_SECONDS,
    MEASURED_CATEGORIES,
    REST_SECONDS,
    Build,
    DevTools,
    MeasurementError,
    ServedBuild,
    Trace,
    add_build_argument,
    at_pace,
    chosen_builds,
    recording_under,
    served,
    taking_turns,
)
from perf.browser_report import browser_report
from perf.recorder import DIRECTORY_VARIABLE, data_dir, record
from perf.report_parts import INTERACTION_AREA, Selection

MOUNTS_PATH = "/api/fileroots/roots"
DEVICES = ("desktop", "phone")
DEVICE_COLUMN = pl.col("detail").str.json_path_match("$.device").alias("device")
DESKTOP_SIZE = (1440, 900)
PHONE_SIZE = (390, 844)
STEP_TIMEOUT_SECONDS = 60
ANSWER_TIMEOUT_SECONDS = 180
RECORDS_TIMEOUT_SECONDS = 15
# The recorder writes about once a second: without a new line for this long everything arrived.
RECORDS_QUIET_SECONDS = 3
SCROLL_STEPS = 20
SCROLL_STEP_PX = 400
RECORDING_LIMIT_MS = 1

# As large as a very long real session: 2,400 messages, about 5 MB.
LONG_SESSION_TURNS = 200
TOOL_CALLS_PER_TURN = 5
TOOL_OUTPUT_LINES = 60
CHAT_PAIRS = 20
FILE_COUNT = 300
CHANGED_FILE_COUNT = 20
OPENED_FILE = "module_100.py"
SEARCHED_WORD = "quokkaberry"
FIRST_QUESTION = f"Question 1 about {SEARCHED_WORD}"
LAST_QUESTION = f"Question {LONG_SESSION_TURNS} about the module"
LAST_CHAT_QUESTION = f"Chat question {CHAT_PAIRS}"
PICKER_PREVIEW = (
    "(() => { const preview = document.querySelector('[data-picker-preview]');"
    " return preview?.textContent.trim() && !preview.querySelector('[data-loading-placeholder]') })()"
)
# Where to click: a sheet or menu that still slides in, or did not begin to, would else put another row under the pointer
CENTER_AT_REST = """async (find) => {
  let before = null
  let stillFrames = 0
  for (let frame = 0; frame < 300; frame++) {
    const element = find()
    element?.scrollIntoView({ block: 'nearest' })
    const { x, y, width, height } = element?.getBoundingClientRect() ?? new DOMRect()
    const center = [x + width / 2, y + height / 2]
    stillFrames = `${center}` === `${before}` ? stillFrames + 1 : 0
    const isOnTop = element?.contains(document.elementFromPoint(...center))
    if (stillFrames >= 3 && isOnTop) return center.map(Math.round).join(' ')
    before = center
    await new Promise(requestAnimationFrame)
  }
  throw new Error('covered or moving')
}"""
PROMPT = "Answer in about 150 words, without any tool: why is the sky blue?"

DESKTOP_STEPS = (
    "app_load.ready",
    *(f"picker_{kind}.{step}" for kind in ("sessions", "chats", "documents") for step in ("shown", "preview")),
    # These two open on a row without a preview: a mounted folder, and the tab in front
    "picker_files.shown",
    "picker_tabs.shown",
    *(f"search_{kind}.results" for kind in ("sessions", "chats", "files", "documents")),
    "switch_tab.shown",
    "open_session.first",
    "open_session.complete",
    "return_session.shown",
    "open_chat.complete",
    "new_session.ready",
    "send.own_message",
    "send.first_output",
    "open_file.shown",
    "open_diff.shown",
    "open_plans.shown",
    "open_board.shown",
)
PHONE_STEPS = (
    "app_load.ready",
    "search_sessions.results",
    "search_files.results",
    "open_session.first",
    "open_session.complete",
    "return_session.shown",
    "open_chat.complete",
    "new_session.ready",
    "send.own_message",
    "send.first_output",
    "open_file.shown",
    "open_board.shown",
)

# Letters and spaces only: each is one key without a modifier
TYPED_SENTENCE = "please read the module again and tell me which of its constants are never used by any other file "
TYPED_MARK = "typing-benchmark:"
# Marks the trace with the length of the text whenever more of it stands in the composer, which has the focus
MARK_TYPED_TEXT = """window.textTyped = new Promise((resolve, reject) => {
  setTimeout(() => reject(new Error('The composer did not show the typed text')), %(timeout_ms)d)
  const text = %(text)s
  const composer = document.activeElement
  const observer = new MutationObserver(() => {
    const shownText = composer.textContent
    if (!text.startsWith(shownText)) return
    performance.mark('%(mark)s' + shownText.length)
    if (shownText !== text) return
    observer.disconnect()
    resolve()
  })
  observer.observe(composer, { subtree: true, childList: true, characterData: true })
}); undefined"""
TYPING_SESSION_TURNS = 50
LAST_TYPING_SESSION_QUESTION = f"Question {TYPING_SESSION_TURNS} about the module"
COMPOSER = '[role="textbox"], textarea'
THREAD_SOCKET_PATH = "/api/threads/ws"
# The engine announces a growing answer at most this often
ANSWER_UPDATE_SECONDS = 0.25
ANSWER_CHARACTERS_PER_UPDATE = 125
# Long enough for the slowest typing: what is left after the last typing is not sent
ANSWER_LENGTH = 60_000
APPENDED_EVENT = "item.appended"

type JsonObject = dict[str, object]


class WayOfTyping(NamedTuple):
    name: str
    key_interval_seconds: float
    text: str
    # What the streaming answer has reached when the typing starts
    answer_length: int


WAYS_OF_TYPING = (
    WayOfTyping("hand", 0.1, TYPED_SENTENCE[:60], answer_length=7_000),
    WayOfTyping("burst", 0.006, (4 * TYPED_SENTENCE).rstrip(), answer_length=13_000),
)


class PageError(RuntimeError):
    """The page did not do what a step of the run waited for."""


class ExpectedRecord(NamedTuple):
    """A record that must arrive; `name` None: any of the area."""

    area: str
    name: str | None
    device: str

    def __str__(self) -> str:
        return " ".join(part for part in (self.device, self.area, self.name) if part)


# Long frames, slow inputs and memory depend on the machine and the length of the run, so their absence says nothing.
EXPECTED_RECORDS = [
    ExpectedRecord(area, name, device)
    for device, steps in zip(DEVICES, (DESKTOP_STEPS, PHONE_STEPS), strict=True)
    for area, name in (
        *((INTERACTION_AREA, step) for step in steps),
        ("browser.frames", "stream"),
        ("browser.frames", "scroll"),
        ("browser.socket", None),
        ("http.request", None),
    )
]


@dataclass(frozen=True)
class Sample:
    """What the run made for itself in the measured instance."""

    name: str
    document_path: str
    chat_title: str
    long_session: str
    plans_session: str
    plans_name: str
    board_repo: Path
    board_name: str


class Page:
    """One browser tab, driven by real mouse and key events."""

    def __init__(self, url: str, size: tuple[int, int], pixel_ratio: int = 1) -> None:
        self._url = url.rstrip("/")
        self._session = f"perf-page-{uuid4().hex[:8]}"
        self._size = size
        self._pixel_ratio = pixel_ratio

    def __enter__(self) -> "Page":
        self._command("set", "viewport", *map(str, (*self._size, self._pixel_ratio)))
        return self

    def __exit__(self, *_exception: object) -> None:
        self._command("close")

    def open(self, path: str) -> None:
        self._command("open", self._url + path)

    def devtools_url(self) -> str:
        """Where the browser takes DevTools commands, for what this class cannot do."""
        return str(self._command("get", "cdp-url")["cdpUrl"])

    def leave(self) -> None:
        """Go to an empty page without the tabs of this one: the records leave when the page gets hidden."""
        self.evaluate("sessionStorage.clear()")
        self._command("open", "about:blank")

    def press(self, key: str) -> None:
        self._command("press", key)

    def type(self, text: str) -> None:
        self._command("keyboard", "type", text)

    def click(self, selector: str, text: str = "", *, is_last: bool = False) -> None:
        """Click the first (with *is_last* the last) visible match of *selector* that holds *text*, once there is one."""
        x, y = self.center_of(selector, text, is_last=is_last)
        self._command("mouse", "move", str(x), str(y))
        self._command("mouse", "down")
        self._command("mouse", "up")

    def center_of(self, selector: str, text: str = "", *, is_last: bool = False) -> tuple[int, int]:
        """Where a click hits that match, once it is there, rests and lies on top."""
        self.wait_for(selector, text)
        try:
            center = str(self.evaluate(f"({CENTER_AT_REST})(() => {_visible(selector, text, is_last=is_last)})"))
        except PageError as error:
            raise PageError(f"{selector} {text} stayed covered or moving") from error
        x, y = map(int, center.split())
        return x, y

    def click_label(self, label: str) -> None:
        self.click(f'[aria-label="{label}"]')

    def scroll_up_and_down(self) -> None:
        self._command("mouse", "move", *(str(length // 2) for length in self._size))
        for pixels in (-SCROLL_STEP_PX, SCROLL_STEP_PX):
            for _ in range(SCROLL_STEPS):
                self._command("mouse", "wheel", str(pixels))

    def wait_for(self, selector: str, text: str = "") -> None:
        try:
            self.wait_until(_visible(selector, text))
        except PageError as error:
            raise PageError(f"{selector} {text} did not show") from error

    def shows(self, selector: str) -> bool:
        return bool(self.evaluate(f"!!{_visible(selector)}"))

    def wait_until(self, condition: str, *, timeout_seconds: float = STEP_TIMEOUT_SECONDS) -> None:
        """Wait until the JavaScript *condition* holds, and then for the paint a record is made after."""
        self._command("wait", "--fn", f"!!({condition})", "--timeout", str(round(timeout_seconds * 1000)))
        next_paint = "await new Promise((done) => requestAnimationFrame(() => setTimeout(done)))"
        self.evaluate(f"(async () => {{ {next_paint}; {next_paint} }})()")

    def evaluate(self, expression: str) -> object:
        return self._command("eval", expression).get("result")

    def _command(self, *arguments: str) -> JsonObject:
        command = ["agent-browser", "--session", self._session, "--json", *arguments]
        completed = subprocess.run(command, capture_output=True, text=True, check=False)
        try:
            answer = json.loads(completed.stdout)
        except ValueError:
            raise PageError(f"agent-browser {arguments[0]} failed: {completed.stderr or completed.stdout}") from None
        if not answer["success"]:
            raise PageError(f"{answer['error']}: {' '.join(arguments)[:200]}")
        return answer["data"] or {}


def _visible(selector: str, text: str = "", *, is_last: bool = False) -> str:
    """The JavaScript expression of the first or last visible match of *selector* whose text or label holds *text*."""
    # A tab in the background stays in the page, hidden: a plain querySelector would find its elements too
    return (
        f"[...document.querySelectorAll({json.dumps(selector)})].{'findLast' if is_last else 'find'}((element) =>"
        " element.checkVisibility({ visibilityProperty: true }) && !element.closest('[inert]')"
        f" && `${{element.ariaLabel ?? ''}} ${{element.textContent}}`.includes({json.dumps(text)}))"
    )


# Neovim draws a file as a picture, so its text is not in the page; it takes the focus once it stands there
NEOVIM_IN_FOCUS = "document.activeElement.closest('main [data-owns-keys]')"


def main() -> None:
    parser = backend_parser(__doc__, runs=10)
    parser.add_argument("--only", choices=["typing"], help="measure typing alone, without the run through the page")
    parser.add_argument(
        "--cpu-slowdown", type=positive_integer, default=1, metavar="FACTOR",
        help="let every build's page compute this many times as slowly while it is typed into (default: 1, full speed)",
    )
    parser.add_argument(
        "--updates-at-once", type=positive_integer, default=1, metavar="COUNT",
        help="hold the streamed answer's updates back until this many go to the page together (default: 1, each when due)",
    )
    add_build_argument(parser)
    parser.add_argument("--page", metavar="URL", help="the frontend's address (default: the instance's in deploy/addresses.json)")
    parser.add_argument(
        "--plans-repo", type=Path, metavar="PATH",
        help="whose plans are opened (default: this repository's main checkout); for a preview the copy that"
        " `bash factory/preview.sh plans <page URL>` makes and names",
    )
    arguments = parser.parse_args()
    is_typing_alone = arguments.only == "typing"
    if arguments.instance == "preview" and not (is_typing_alone or (arguments.page and arguments.plans_repo)):
        parser.error("a preview needs --page and --plans-repo")
    backend = chosen_backend(parser, arguments)
    if is_typing_alone or arguments.builds:
        conditions = TypingConditions(arguments.cpu_slowdown, arguments.updates_at_once)
        measure_typing(backend, chosen_builds(parser, arguments), arguments.runs, conditions)
    else:
        print("Typing is left out: it is measured in static exports, named with --build")
    if not is_typing_alone:
        measure_page(backend, arguments)


def measure_page(backend: Backend, arguments: argparse.Namespace) -> None:
    """Go through the page and report what it recorded; exits naming what failed or did not arrive."""
    page_url = arguments.page or default_page_url(backend.instance)
    plans_repo = (arguments.plans_repo or main_checkout()).resolve()

    source = recording_source(backend)
    with sample_content(backend, plans_repo) as sample:
        started_at = datetime.now(UTC)
        failures = run_rounds(page_url, sample, arguments.runs)
        wait_for_records(source)
    page_instance = "preview" if backend.instance == "preview" else "agent"
    records = records_of_run(source, started_at, page_instance)
    for device in DEVICES:
        # The servers' records name no device: they belong to the waits of the same trace
        records_of_device = records.filter(DEVICE_COLUMN.is_null() | (device == DEVICE_COLUMN))
        print(f"\n== {device} ==\n{report(records_of_device, started_at, page_instance)}")
    print(f"\n{recording_cost(records)}")
    problems = [*failures, *missing_records(records), *refused_batches(records)]
    if problems:
        raise SystemExit("\n".join(["", "The run is not complete:", *(f"  {problem}" for problem in problems)]))


def run_rounds(page_url: str, sample: Sample, round_count: int) -> list[str]:
    """Go through every interaction *round_count* times on desktop and phone; what failed, a line each."""
    failures = []
    for device, size, run_device in zip(DEVICES, (DESKTOP_SIZE, PHONE_SIZE), (run_desktop, run_phone), strict=True):
        with Page(page_url, size) as page:
            for round_number in range(1, round_count + 1):
                print(f"{device}, round {round_number} of {round_count}, machine load {os.getloadavg()[0]:.0f}", flush=True)
                try:
                    run_device(page, sample)
                except PageError as error:
                    failures.append(f"{device}, round {round_number} stopped: {error}")
                page.leave()
    return failures


def run_desktop(page: Page, sample: Sample) -> None:
    page.open(link_to({"kind": "document", "path": sample.document_path, "project_slug": sample.name}))
    page.wait_until(f"document.body.textContent.includes({json.dumps(document_heading(sample.name))}) || {NEOVIM_IN_FOCUS}")

    open_new_tab(page)
    use_picker(page, "Alt+a", search=SEARCHED_WORD)
    use_picker(page, "Alt+c", search=SEARCHED_WORD)
    use_picker(page, "Alt+o", search="module_7", has_preview=False)
    use_picker(page, "Alt+x", search=sample.name)
    page.evaluate("document.activeElement.blur()")
    use_picker(page, "Space", has_preview=False)

    pick(page, "Alt+c", sample.chat_title)
    page.wait_for("main", LAST_CHAT_QUESTION)

    open_new_tab(page)
    pick(page, "Alt+a", sample.long_session)
    page.wait_for("main", LAST_QUESTION)
    # One tick per loaded turn: all of them stand there once the earlier ones were read too
    page.wait_until(f"{_visible('[data-turn-rail]')}?.firstElementChild.childElementCount === {LONG_SESSION_TURNS}")
    page.scroll_up_and_down()
    page.evaluate("document.activeElement.blur()")
    page.press("Tab")
    page.wait_until(f"!{_visible('main', LAST_QUESTION)}")
    page.press("Shift+Tab")
    page.wait_for("main", LAST_QUESTION)

    open_new_tab(page)
    page.click('button[aria-label^="Project:"]')
    page.click('[role="option"]', sample.name)
    page.wait_for(f'[aria-label="Project: {sample.name}"]')
    send_prompt(page)
    send_prompt(page)

    open_new_tab(page)
    show_in_sidebar(page, sample.name)
    page.click('nav[aria-label="Workspace"] button', OPENED_FILE)
    # The file's editor, or Neovim where the user chose it
    page.wait_until(f"{_visible('main textarea')}?.value || {NEOVIM_IN_FOCUS}")
    open_new_tab(page)
    page.click_label(f"More actions for {sample.name}")
    page.click_label(f"Open diff for {sample.name}")
    page.wait_for("main", "changed_value")
    open_new_tab(page)
    page.click_label(f"More actions for {sample.board_name}")
    page.click_label(f"Open task board for {sample.board_name}")
    # Only a card tells a board that was read from one that still loads
    page.wait_for('main [aria-label="Age"]')

    open_new_tab(page)
    pick(page, "Alt+a", sample.plans_session)
    page.wait_for("main", FIRST_QUESTION)
    open_plans(page, sample.plans_name)


def link_to(item: Mapping[str, str]) -> str:
    """The path that opens the app with *item* in a tab."""
    return f"/?open={base64.urlsafe_b64encode(json.dumps(item).encode()).decode()}"


def open_plans(page: Page, project: str) -> None:
    """Open all plans of *project* from its row in the sidebar, then their graph, and close both for the next round."""
    project_buttons = f'[aria-label="{project} sections"]'
    if not page.shows(project_buttons):
        # The last one: the board's repository may have the same name, and `sample_content` mounts it first
        row = f'div:has([aria-label="More actions for {project}"])'
        page.click(f'{row} > button[aria-expanded="false"]:not([aria-haspopup])', is_last=True)
    page.click(f'{project_buttons} [aria-label="factory"]')
    # The groups of plans show once the plans were read
    page.wait_for('section[aria-label="Landed"]')
    page.click('[aria-label="Show the factory\'s"] button', "Graph")
    page.wait_for("[data-plan-graph-card]")
    page.click_label("factory")


def run_phone(page: Page, sample: Sample) -> None:
    page.open("/m/sessions")
    page.wait_for("a", sample.long_session)
    page.click_label("Search sessions")
    page.type(SEARCHED_WORD)
    # The results have no headings, and name what was found by its title
    page.wait_until(f"{_visible('main a', sample.long_session)} && !{_visible('main h2')} && !{_visible('main p', 'Searching')}")
    page.press("Control+a")
    page.press("Delete")

    page.click("main a", sample.long_session)
    page.wait_for("main", LAST_QUESTION)
    # "Show earlier (580)" counts the loaded entries not shown yet: more than one per turn once all were read
    page.wait_until(f"/\\d+/.exec({_visible('main button', 'Show earlier')}?.textContent)?.[0] > {LONG_SESSION_TURNS}")
    page.scroll_up_and_down()
    page.click_label("Back")
    page.click("main a", sample.long_session)
    page.wait_for("main", LAST_QUESTION)
    page.click_label("Back")
    page.click("main a", sample.chat_title)
    page.wait_for("main", LAST_CHAT_QUESTION)
    page.click_label("Back")

    page.click("nav a", "Files")
    page.click_label("Search files")
    page.type("module_7")
    page.click("main a", "module_77.py")
    page.wait_for("main", "value_99")
    page.click_label("Back")
    open_phone_board(page)
    chosen_board = f'[aria-label="Repository: {sample.board_repo.name}"]'
    if not page.shows(chosen_board):
        page.click('[aria-label^="Repository:"]')
        page.click("button[aria-pressed]", sample.board_repo.name + str(sample.board_repo).replace(str(Path.home()), "~"))
        # The browser keeps the choice: a page loaded now reads this board at the tap, and so does every later round
        page.wait_for(chosen_board)
        page.open("/m/sessions")
        open_phone_board(page)

    page.click_label("New session")
    page.click('[aria-label^="Project:"]')
    page.click("button[aria-pressed]", sample.name)
    page.wait_for(f'[aria-label="Project: {sample.name}"]')
    send_prompt(page)


def open_new_tab(page: Page) -> None:
    # Neovim keeps every key to itself while it has the focus
    page.evaluate("document.activeElement.blur()")
    page.press("Alt+t")
    page.wait_for('button[aria-label^="Project:"]')


def use_picker(page: Page, key: str, *, search: str = "", has_preview: bool = True) -> None:
    """Open a picker, wait for its preview, search in it and close it."""
    page.press(key)
    page.wait_for('[role="option"]')
    if has_preview:
        page.wait_until(PICKER_PREVIEW)
    if search:
        page.type(search)
        page.wait_for('[role="option"]', search)
    page.press("Escape")
    page.wait_until(f"!{_visible('[role=combobox]')}")


def pick(page: Page, key: str, title: str) -> None:
    page.press(key)
    page.wait_for('[role="option"]')
    page.type(title)
    page.click('[role="option"]', title)


def open_phone_board(page: Page) -> None:
    page.click("nav a", "Factory")
    # Drawn only once the tasks were read
    page.wait_for("main a", "New task")


def send_prompt(page: Page) -> None:
    """Send `PROMPT` and wait until the answer ended."""
    page.click('[role="textbox"], textarea')
    page.type(PROMPT)
    page.click('[aria-label^="Send"]')
    page.wait_for('[aria-label^="Stop"]')
    page.wait_until(f"!{_visible('[aria-label^=\"Stop\"]')}", timeout_seconds=ANSWER_TIMEOUT_SECONDS)


def show_in_sidebar(page: Page, project: str) -> None:
    """Open the sidebar and the files of *project* in it, where a round before did not leave them open."""
    if page.shows('[aria-label="Open sidebar"]'):
        page.click_label("Open sidebar")
    page.wait_for(f'[aria-label="More actions for {project}"]')
    if page.shows(f'[aria-label="Expand {project}"]'):
        page.click_label(f"Expand {project}")


class Typed(NamedTuple):
    """What typing one text once was like for the user."""

    key_waits_ms: list[float]
    whole_ms: float
    # Between two keys as the page got them: more than asked for when the browser cannot be fed at that pace
    key_gap_ms: float
    long_frame_count: int
    machine_load: float


class TypingConditions(NamedTuple):
    """What makes the page slower than it is on this machine."""

    cpu_slowdown: int
    updates_at_once: int

    def record_kind(self) -> str:
        """The start of the records' names, one per conditions: a report compares records by name, whatever their detail says."""
        slowed = "" if self.cpu_slowdown == 1 else f"_slowed_{self.cpu_slowdown}x"
        bunched = "" if self.updates_at_once == 1 else f"_bunched_{self.updates_at_once}"
        return f"typing{slowed}{bunched}"


@dataclass(frozen=True)
class TypingDesk:
    """The browser tab that types, and the session it types in."""

    page: Page
    devtools: DevTools
    thread_id: str
    session_link: str
    conditions: TypingConditions


def measure_typing(backend: Backend, builds: Sequence[Build], run_count: int, conditions: TypingConditions) -> None:
    """Measure, print and record typing in each of *builds*."""
    runs: dict[str, dict[str, list[Typed]]] = {build.label: defaultdict(list) for build in builds}
    answer_forms = {build.label: "appended" if knows_appended_text(build) else "whole" for build in builds}
    with typing_session(backend) as (thread_id, session_link), ExitStack() as cleanup:
        servers = {build.label: cleanup.enter_context(served(build.folder, backend.url)) for build in builds}
        page = cleanup.enter_context(Page("", DESKTOP_SIZE))
        first_url = servers[builds[0].label].url
        page.open(first_url)
        devtools = DevTools(cleanup.enter_context(connect_devtools(page.devtools_url(), max_size=None)), first_url)
        desk = TypingDesk(page, devtools, thread_id, session_link, conditions)
        browser, is_painted_on_gpu = devtools.describe_browser(), devtools.is_painting_on_gpu()

        print("Run that is not counted", flush=True)
        for build in builds:
            type_in_session(desk, servers[build.label], answer_forms[build.label])
        for build in taking_turns(builds, run_count):
            for case, typed in type_in_session(desk, servers[build.label], answer_forms[build.label]).items():
                runs[build.label][case].append(typed)
                print(f"  {typing_line(case, build.label, typed)}", flush=True)
    print_typing(runs, run_count)
    lengths = ", ".join(f"{way.name} at {way.answer_length:,} characters" for way in WAYS_OF_TYPING)
    print(f"  Typing into a streaming answer of {len(scripted_answer()):,} characters starts: {lengths}")
    print(f"  {browser}")
    cpu_slowdown, updates_at_once = conditions
    print(f"  CPU of the page while typing: {'full speed' if cpu_slowdown == 1 else f'slowed {cpu_slowdown} times'}")
    print(f"  Updates of the answer sent at once: {updates_at_once}")
    for build in builds:
        answer_form = answer_forms[build.label]
        print(f"  {build.label} got the growing answer as {answer_form} text")
        with recording_under(build, backend.instance):
            record_typing(runs[build.label], conditions, {"gpu": is_painted_on_gpu, "answer": answer_form})


def knows_appended_text(build: Build) -> bool:
    return any(APPENDED_EVENT in script.read_text(encoding="utf-8") for script in build.folder.rglob("*.js"))


@contextmanager
def typing_session(backend: Backend) -> Iterator[tuple[str, str]]:
    """Make the session to type in, by its thread id and its link, and remove it again."""
    settings = backend.request("GET", "/api/settings").json()
    with ExitStack() as cleanup:
        cleanup.callback(restore_settings, backend, settings)
        folder = Path(cleanup.enter_context(TemporaryDirectory(prefix="typing-benchmark-")))
        mount(backend, folder, cleanup)
        cleanup.callback(delete_sessions, backend, folder.name)
        title = f"Session of {folder.name}"
        thread_id = create_session(backend, pi_sessions_folder(backend), folder, title, turn_count=TYPING_SESSION_TURNS)
        yield thread_id, link_to({"kind": "thread", "thread_id": thread_id, "cwd": str(folder)})


def type_in_session(desk: TypingDesk, server: ServedBuild, answer_form: str) -> dict[str, Typed]:
    """Type in each way into the newly opened session, first idle and then while the answer streams."""
    page = desk.page
    page.open(server.url + desk.session_link)
    page.wait_for("main", LAST_TYPING_SESSION_QUESTION)
    server.wait_until_quiet()
    page.click(COMPOSER)
    desk.devtools.slow_cpu(desk.conditions.cpu_slowdown)
    typed = {f"idle.{way.name}": type_text(desk, way) for way in WAYS_OF_TYPING}

    opening, growth = answer_frames(desk.thread_id, answer_form)
    server.send_to_page(THREAD_SOCKET_PATH, opening, interval_seconds=0).result()
    started_at = monotonic()
    answer = server.send_to_page(
        THREAD_SOCKET_PATH, growth, interval_seconds=ANSWER_UPDATE_SECONDS, frames_at_once=desk.conditions.updates_at_once,
    )
    try:
        for way in WAYS_OF_TYPING:
            due_at = started_at + way.answer_length / ANSWER_CHARACTERS_PER_UPDATE * ANSWER_UPDATE_SECONDS
            if monotonic() > due_at:
                raise MeasurementError(f"The answer grew past {way.answer_length} characters before the typing began")
            sleep(due_at - monotonic())
            # Else an export that ignores the form it gets would pass for a fast one
            if not desk.devtools.evaluate(f"document.body.textContent.includes({json.dumps(part_heading_before(way.answer_length))})"):
                raise MeasurementError("The page does not show the growing answer")
            typed[f"stream.{way.name}"] = type_text(desk, way)
            if answer.done():
                answer.result()
                raise MeasurementError("The answer ended before the typing did")
    finally:
        answer.cancel()
    desk.devtools.slow_cpu(1)
    page.leave()
    return typed


def type_text(desk: TypingDesk, way: WayOfTyping) -> Typed:
    """Type into the empty composer, and empty it again."""
    devtools, text = desk.devtools, way.text
    settings = {"timeout_ms": EFFECT_TIMEOUT_SECONDS * 1000, "text": json.dumps(text), "mark": TYPED_MARK}
    devtools.evaluate(MARK_TYPED_TEXT % settings)
    machine_load = os.getloadavg()[0]
    with devtools.tracing(MEASURED_CATEGORIES) as events:
        for character in at_pace(text, way.key_interval_seconds):
            devtools.press_key(character)
        devtools.evaluate("window.textTyped")
        # For the picture of the last key
        sleep(REST_SECONDS)
    desk.page.press("Control+a")
    desk.page.press("Delete")
    desk.page.wait_until(f"!document.activeElement.textContent.includes({json.dumps(text[:20])})")
    return typed_in(Trace(events), len(text), machine_load)


def typed_in(trace: Trace, key_count: int, machine_load: float) -> Typed:
    """Match each key press with the first picture of a text that holds its character."""
    pressed_at = [key.began for key in trace.inputs("keydown")]
    if len(pressed_at) != key_count:
        raise MeasurementError(f"The page got {len(pressed_at)} of {key_count} keys")
    frames = trace.frames()
    shown_at: list[float] = []
    for length, marked_at in trace.marks(TYPED_MARK):
        picture = max(frame for frame in frames if frame.began <= marked_at)
        shown_at += [picture.shown] * (int(length) - len(shown_at))
    waits = [shown - pressed for pressed, shown in zip(pressed_at, shown_at, strict=True)]
    gaps = [later - earlier for earlier, later in pairwise(pressed_at)]
    return Typed(waits, shown_at[-1] - pressed_at[0], percentile(gaps, 50), trace.long_frame_count(), machine_load)


def answer_frames(thread_id: str, answer_form: str) -> tuple[list[str], list[str]]:
    """The socket's frames of a scripted turn: those that open it, and those that come at the pace of a growing answer."""
    cursors = count(1)
    turn = {"turn": "typing-benchmark-turn", "at": datetime.now(UTC).isoformat()}
    answer = {"id": "typing-benchmark-answer", **turn, "type": "assistant"}
    text = scripted_answer()

    def frame(kind: str, **fields: object) -> str:
        event = {"type": kind, "cursor": f"typing-benchmark-{next(cursors)}", "session": thread_id, "at": turn["at"], **fields}
        return json.dumps({"type": "event", "threadId": thread_id, "event": event})

    def growth(length: int) -> str:
        if answer_form == "whole":
            return frame("item.updated", item={**answer, "text": text[:length]})
        offset = length - ANSWER_CHARACTERS_PER_UPDATE
        return frame(APPENDED_EVENT, itemId=answer["id"], offset=offset, text=text[offset:length])

    question = {"id": "typing-benchmark-question", **turn, "type": "user", "content": [text_block("Describe every module.")]}
    opening = [frame("turn.started", turn=turn["turn"]), frame("item.added", item=question)]
    lengths = range(ANSWER_CHARACTERS_PER_UPDATE, len(text) + 1, ANSWER_CHARACTERS_PER_UPDATE)
    return opening, [
        frame("item.added", item={**answer, "text": text[:lengths[0]]}),
        *(growth(length) for length in lengths[1:]),
    ]


def scripted_answer() -> str:
    """About `ANSWER_LENGTH` characters of markdown, in sections of a paragraph, a list, a table, a formula and code each."""
    section_count = round(ANSWER_LENGTH / len(scripted_section(1)))
    return "".join(map(scripted_section, range(1, section_count + 1)))


def part_heading_before(length: int) -> str:
    """The heading of the last section that is complete in the first *length* characters of the answer."""
    complete_sections = scripted_answer()[:length].split("## ")[1:-1]
    return complete_sections[-1].splitlines()[0]


def scripted_section(number: int) -> str:
    return (
        f"## Part {number}\n\nModule {number} keeps its **constants** in one place, so that `load_{number}` reads them once and"
        f" every caller gets the same values. A changed value reaches [the callers](https://example.test/{number}) with the next"
        " import, and a missing one stops the start with a message that names it.\n\n"
        f"1. Read `module_{number}.py`\n2. Compare the values with *those measured*\n   - `value_1` is the first\n"
        "   - `value_99` is the last\n3. Write the difference down\n\n"
        f"| Name | Value | Meaning |\n| --- | ---: | --- |\n| `value_1` | {number} | where it begins |\n"
        f"| `value_2` | {2 * number} | how far it goes |\n\n"
        f"The mean of all values $x_i$ is\n\n$$\\bar{{x}} = \\frac{{1}}{{{number}}} \\sum_{{i=1}}^{{{number}}} x_i$$\n\n"
        f"```python\ndef load_{number}(path: Path) -> dict[str, int]:\n    lines = path.read_text().splitlines()\n"
        "    pairs = (line.split(\" = \") for line in lines if line)\n"
        "    return {name: int(value) for name, value in pairs}\n```\n\n"
    )


def typing_figures(case: str, typed: Typed) -> dict[str, float]:
    figures = {
        f"{case}.p50": percentile(typed.key_waits_ms, 50), f"{case}.p95": percentile(typed.key_waits_ms, 95),
        f"{case}.max": max(typed.key_waits_ms),
    }
    return {**figures, f"{case}.whole": typed.whole_ms} if case.endswith("burst") else figures


def typing_line(case: str, label: str, typed: Typed) -> str:
    figures = typing_figures(case, typed).items()
    described = "  ".join(f"{name.rpartition('.')[2]} {ms:.0f}" for name, ms in figures)
    return f"{case}  {label}  {described}  load {typed.machine_load:.1f}"


def record_typing(runs: Mapping[str, Sequence[Typed]], conditions: TypingConditions, detail: Mapping[str, str | bool]) -> None:
    for case, typed_texts in runs.items():
        for run, typed in enumerate(typed_texts, 1):
            about_run = {
                "run": run, "load": round(typed.machine_load, 1), "long_frames": typed.long_frame_count,
                "key_gap_ms": round(typed.key_gap_ms, 1), **conditions._asdict(), **detail,
            }
            for name, ms in typing_figures(case, typed).items():
                record("bench.page", f"{conditions.record_kind()}.{name}", ms=ms, detail=about_run)


def print_typing(runs: Mapping[str, Mapping[str, Sequence[Typed]]], run_count: int) -> None:
    """One line per case and build, its percentiles over the keys of all runs, the other figures the median of the runs."""
    print(f"\nbench.page: ms from a key press to its picture, {run_count} runs per build")
    width = max(map(len, runs))
    print(f"  {'':12}  {'':{width}}     p50     p95     max   whole  key gap  long frames  load")
    for case in next(iter(runs.values())):
        for label, its_runs in runs.items():
            typed_texts = its_runs[case]
            waits = [wait for typed in typed_texts for wait in typed.key_waits_ms]
            whole, gap, long_frames, load = (
                percentile([getattr(typed, figure) for typed in typed_texts], 50)
                for figure in ("whole_ms", "key_gap_ms", "long_frame_count", "machine_load")
            )
            print(
                f"  {case:12}  {label:{width}}  {percentile(waits, 50):6.0f}  {percentile(waits, 95):6.0f}  {max(waits):6.0f}"
                f"  {whole:6.0f}  {gap:7.1f}  {long_frames:11.0f}  {load:4.1f}"
            )


def document_name(sample_name: str) -> str:
    return f"{sample_name}.md"


def document_heading(sample_name: str) -> str:
    return f"Document of {sample_name}"


@contextmanager
def sample_content(backend: Backend, plans_repo: Path) -> Iterator[Sample]:
    """Make what the run opens and writes into, and take all of it away again."""
    name = f"perf-page-{uuid4().hex[:8]}"
    folder = plans_repo.parent / name
    settings = backend.request("GET", "/api/settings").json()
    with ExitStack() as cleanup:
        cleanup.callback(restore_settings, backend, settings)
        create_repository(folder, cleanup)
        mount(backend, folder, cleanup)
        board_repo = main_checkout()
        mounted_folders = backend.request("GET", MOUNTS_PATH).json()["roots"]
        if str(board_repo) not in mounted_folders:
            mount(backend, board_repo, cleanup)
        if plans_repo != board_repo:
            # Below the board's repository: a preview's copy has the same name, and only the order tells the two apart
            if str(plans_repo) in mounted_folders:
                unmount(backend, plans_repo)
                cleanup.callback(backend.request, "POST", MOUNTS_PATH, body={"path": str(plans_repo)})
            mount(backend, plans_repo, cleanup)

        backend.request("POST", "/api/projects", body={"name": name})
        cleanup.callback(backend.request, "DELETE", f"/api/projects/{name}")
        document = {"slug": name, "name": document_name(name), "content": f"# {document_heading(name)}\n\nSome text.\n"}
        document_path = backend.request("POST", "/api/documents/write", body=document).json()["path"]
        chat_title = f"Chat of {name}"
        create_chat(backend, name, chat_title, cleanup)

        cleanup.callback(delete_sessions, backend, name)
        sessions_folder = pi_sessions_folder(backend)
        long_session, plans_session = f"Long session of {name}", f"Plans session of {name}"
        create_session(backend, sessions_folder, folder, long_session, turn_count=LONG_SESSION_TURNS)
        create_session(backend, sessions_folder, plans_repo, plans_session, turn_count=1)
        yield Sample(
            name=name,
            document_path=document_path,
            chat_title=chat_title,
            long_session=long_session,
            plans_session=plans_session,
            plans_name=sidebar_name(backend, plans_repo),
            board_repo=board_repo,
            board_name=sidebar_name(backend, board_repo),
        )


def create_repository(folder: Path, cleanup: ExitStack) -> None:
    """Make a git repository of `FILE_COUNT` files, of which `CHANGED_FILE_COUNT` have uncommitted changes."""
    folder.mkdir()
    cleanup.callback(shutil.rmtree, folder)
    files = [folder / f"module_{number}.py" for number in range(1, FILE_COUNT + 1)]
    for file in files:
        file.write_text("".join(f"value_{line} = {line}\n" for line in range(100)))
    # Else the page asks at the first message how to set the repository up, and `send` would count until the answer
    project_settings = folder / ".agents" / "place.md"
    project_settings.parent.mkdir()
    project_settings.write_text("---\nworktree: false\n---\n")
    # Git would run the user's hooks and ask for the signing key
    environment = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull}
    identity = ["-c", "user.name=Benchmark", "-c", "user.email=benchmark@example.test"]
    for arguments in (["init", "--quiet"], ["add", "--all"], [*identity, "commit", "--quiet", "--message=Add the modules"]):
        subprocess.run(["git", "-C", str(folder), *arguments], check=True, env=environment)
    for file in files[:CHANGED_FILE_COUNT]:
        file.write_text(file.read_text().replace("value_50", "changed_value"))


def mount(backend: Backend, folder: Path, cleanup: ExitStack) -> None:
    backend.request("POST", MOUNTS_PATH, body={"path": str(folder)})
    cleanup.callback(unmount, backend, folder)


def unmount(backend: Backend, folder: Path) -> None:
    backend.request("DELETE", f"{MOUNTS_PATH}?{httpx.QueryParams(path=str(folder))}")


def create_chat(backend: Backend, name: str, title: str, cleanup: ExitStack) -> None:
    texts = [f"What is {SEARCHED_WORD}?", f"The answer about {SEARCHED_WORD}."]
    texts += [text for number in range(2, CHAT_PAIRS + 1) for text in (f"Chat question {number}", answer_text(number))]
    messages = [{"role": "assistant" if index % 2 else "user", "content": text} for index, text in enumerate(texts)]
    path = f"/api/chat-histories/{name}.json"
    backend.request("PUT", path, body={"title": title, "chat_id": name, "messages": messages})
    cleanup.callback(backend.request, "DELETE", path)


def create_session(backend: Backend, sessions_folder: Path, folder: Path, title: str, *, turn_count: int) -> str:
    """Start a session and write *turn_count* finished turns into its file; its thread id."""
    thread = backend.request("POST", "/api/threads", body={"cwd": str(folder), "title": title}).json()
    # Answered by the running agent: from then on it writes nothing into the file until it gets a message
    backend.request("GET", f"/api/threads/{thread['threadId']}/commands")
    file = next(sessions_folder.rglob(f"*_{thread['harnessSessionId']}.jsonl"))
    last_entry = json.loads(file.read_text().splitlines()[-1])
    with file.open("a") as session:
        session.writelines(f"{json.dumps(entry)}\n" for entry in session_entries(last_entry["id"], turn_count))
    return thread["threadId"]


def session_entries(parent_id: str, turn_count: int) -> Iterator[JsonObject]:
    """The session file entries of `turn_count` turns, chained after `parent_id`."""
    started_at = datetime.now(UTC)
    messages = [message for number in range(1, turn_count + 1) for message in turn_messages(number)]
    for index, message in enumerate(messages):
        entry_id, at = f"{index:08x}", started_at + timedelta(milliseconds=index)
        yield {
            "type": "message",
            "id": entry_id,
            "parentId": parent_id,
            "timestamp": at.isoformat(timespec="milliseconds").replace("+00:00", "Z"),
            "message": {**message, "timestamp": round(at.timestamp() * 1000)},
        }
        parent_id = entry_id


def turn_messages(number: int) -> Iterator[JsonObject]:
    """A question, `TOOL_CALLS_PER_TURN` tool calls with their output, and the answer."""
    yield {"role": "user", "content": [text_block(FIRST_QUESTION if number == 1 else f"Question {number} about the module")]}
    for call_number in range(TOOL_CALLS_PER_TURN):
        call_id = f"call_{number}_{call_number}"
        arguments = {"command": f"cat module_{number}.py"}
        yield assistant_message({"type": "toolCall", "id": call_id, "name": "bash", "arguments": arguments}, "toolUse")
        output = "".join(f"value_{line} = {line}  # call {call_number} of turn {number}\n" for line in range(TOOL_OUTPUT_LINES))
        result = {"toolCallId": call_id, "toolName": "bash", "isError": False, "content": [text_block(output)]}
        yield {"role": "toolResult", **result}
    yield assistant_message(text_block(answer_text(number)), "stop")


def assistant_message(block: JsonObject, stop_reason: str) -> JsonObject:
    no_tokens = {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0}
    usage = {**no_tokens, "totalTokens": 0, "cost": {**no_tokens, "total": 0}}
    model = {"api": "benchmark", "provider": "benchmark", "model": "benchmark"}
    return {"role": "assistant", "content": [block], **model, "usage": usage, "stopReason": stop_reason}


def text_block(text: str) -> JsonObject:
    return {"type": "text", "text": text}


def answer_text(number: int) -> str:
    return (
        f"## Module {number}\n\nIt holds **constants** only:\n\n- `value_1` is the first\n- `value_99` is the last\n\n"
        f"| Name | Value |\n| --- | --- |\n| `value_1` | 1 |\n| `value_2` | 2 |\n\n```python\nprint(value_{number})\n```\n"
    )


def pi_sessions_folder(backend: Backend) -> Path:
    """Where the engine of *backend* keeps its session files: a preview runs one of its own."""
    engine_folder = backend.environment_variable("GIGACHAD_ENGINE_DIR")
    return Path(engine_folder) / "sessions" if engine_folder else SESSIONS_FOLDER


def sidebar_name(backend: Backend, repo: Path) -> str:
    projects = backend.request("GET", "/api/projects").json()["projects"]
    return next((project["name"] for project in projects if project.get("linked_root") == str(repo)), repo.name)


def delete_sessions(backend: Backend, name: str) -> None:
    """Delete the sessions the run and its pages started: *name* is in their title or in their folder."""
    for thread in backend.request("GET", "/api/threads").json():
        if name in f"{thread['title']} {thread['cwd']}":
            backend.request("DELETE", f"/api/threads/{thread['threadId']}")


def restore_settings(backend: Backend, settings: Mapping[str, object]) -> None:
    """Undo what using the page changed, as the last used model; null resets a setting that was not set before."""
    present_settings = backend.request("GET", "/api/settings").json()
    backend.request("PATCH", "/api/settings", body={**dict.fromkeys(present_settings), **settings})


def recording_source(backend: Backend) -> str:
    """The name of the raw record file `backend` writes."""
    trace = uuid4().hex
    backend.request("GET", "/healthz", trace=trace)
    deadline = monotonic() + RECORDS_TIMEOUT_SECONDS
    while monotonic() < deadline:
        today = datetime.now(UTC).date()
        sources = store.scan_raw_day(today).filter(pl.col("trace") == trace).select("source").collect()
        if not sources.is_empty():
            return sources.item()
        sleep(1)
    raise SystemExit(f"{backend.url} writes no performance records below {data_dir()}: there is nothing to measure")


def wait_for_records(source: str) -> None:
    """Wait until the measured backend stored what the pages sent last."""
    deadline = monotonic() + RECORDS_TIMEOUT_SECONDS
    while monotonic() < deadline:
        raw_files = store.raw_day_dir(datetime.now(UTC).date()).glob(source)
        last_write = max((file.stat().st_mtime for file in raw_files), default=0)
        if datetime.now(UTC).timestamp() - last_write > RECORDS_QUIET_SECONDS:
            return
        sleep(1)


def records_of_run(source: str, started_at: datetime, instance: str) -> pl.DataFrame:
    """The records of the run's pages and, for the split of a wait, those of every process under their traces."""
    all_records = store.scan_records(started_at.date(), datetime.now(UTC).date()).filter(pl.col("at") >= started_at).collect()
    is_of_pages = (pl.col("source") == source) & (pl.col("instance") == instance)
    traces = all_records.filter(is_of_pages)["trace"].drop_nulls().unique()
    return all_records.filter(is_of_pages | pl.col("trace").is_in(traces.to_list()))


def report(records: pl.DataFrame, started_at: datetime, instance: str) -> str:
    """The browser report of `records` alone."""
    with TemporaryDirectory() as folder, records_read_from(folder):
        for (day, source), written in records.group_by("date", "source"):
            raw_folder = store.raw_day_dir(day)
            raw_folder.mkdir(parents=True, exist_ok=True)
            (raw_folder / source).write_text("".join(f"{raw_line(**row)}\n" for row in written.iter_rows(named=True)))
        return browser_report(started_at.date(), datetime.now(UTC).date(), Selection(instance=instance))


@contextmanager
def records_read_from(folder: str) -> Iterator[None]:
    previous_folder = os.environ.get(DIRECTORY_VARIABLE)
    os.environ[DIRECTORY_VARIABLE] = folder
    try:
        yield
    finally:
        if previous_folder is None:
            del os.environ[DIRECTORY_VARIABLE]
        else:
            os.environ[DIRECTORY_VARIABLE] = previous_folder


def raw_line(at: datetime, detail: str | None, **columns: object) -> str:
    """The raw record line of one stored row."""
    fields = {name: value for name, value in columns.items() if name in store.LINE_SCHEMA and value is not None}
    if detail is not None:
        fields["detail"] = json.loads(detail)
    return json.dumps({"at": at.isoformat(timespec="milliseconds").replace("+00:00", "Z"), **fields})


def missing_records(records: pl.DataFrame) -> list[str]:
    arrived = {ExpectedRecord(*row) for row in records.select("area", "name", DEVICE_COLUMN).unique().iter_rows()}
    arrived |= {record._replace(name=None) for record in arrived}
    return [f"no record of {expected}" for expected in EXPECTED_RECORDS if expected not in arrived]


def refused_batches(records: pl.DataFrame) -> list[str]:
    # One bad record makes the backend refuse its whole batch, which the page drops without a word
    batches = records.filter(pl.col("name") == "POST /api/perf/records", pl.col("outcome") != "ok")
    return [f"the backend refused {batches.height} batches of records"] if batches.height else []


def recording_cost(records: pl.DataFrame) -> str:
    """What the recording itself took of the page's main thread, against its limit."""
    cost = pl.col("detail").str.json_path_match("$.recording_ms").cast(pl.Float64).alias("cost")
    steps = records.filter(pl.col("area") == INTERACTION_AREA).select("name", cost).drop_nulls().sort("cost", descending=True)
    if steps.is_empty():
        return ""
    over_limit = steps.filter(pl.col("cost") >= RECORDING_LIMIT_MS)
    names = f": {', '.join(over_limit['name'].unique().sort())}" if over_limit.height else ""
    median_ms = percentile(steps["cost"].to_list(), 50)
    return (
        f"Recording took {median_ms:.1f} ms of an interaction at the median, at most {steps['cost'][0]:.1f} ms"
        f" ({steps['name'][0]}); {over_limit.height} of {steps.height} steps reached the limit of {RECORDING_LIMIT_MS} ms{names}"
    )


if __name__ == "__main__":
    main()
