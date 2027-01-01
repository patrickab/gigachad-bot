"""Measures what a user waits for in the web app: a headless browser goes through it on desktop and phone size.

Measured: the page's own records of each interaction, printed as one report per device. The run fails naming each expected
record that did not arrive. `perf.report --browser --instance agent` (`preview` for a preview) shows the records among all
others. Another agent's browser on the same instance at that time counts as part of the run.

Needs: the `agent-browser` command, a running backend on this machine, and a task card on the factory's board of this
repository's main checkout, which is also the board shown in a preview. A preview needs `--page` and `--plans-repo`.
Each round starts and answers three sessions, so it costs a little model use.

Leaves behind: the records. The repository, project, chat and sessions it makes are removed after the run, also after a
failure or Ctrl-C, and changed settings get their value back. A `--plans-repo` other than the main checkout is mounted
last in the sidebar for the run, and stays there afterwards if it was mounted before.
"""

import base64
from collections.abc import Iterator, Mapping
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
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

from perf import store
from perf.bench.common import Backend, backend_parser, default_page_url, main_checkout, measured_backend, percentile
from perf.bench.open_session import SESSIONS_FOLDER
from perf.browser_report import browser_report
from perf.recorder import DIRECTORY_VARIABLE, data_dir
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

type JsonObject = dict[str, object]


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
    parser.add_argument("--page", metavar="URL", help="the frontend's address (default: the instance's in deploy/addresses.json)")
    parser.add_argument(
        "--plans-repo", type=Path, metavar="PATH",
        help="whose plans are opened (default: this repository's main checkout); for a preview the copy that"
        " `bash factory/preview.sh plans <page URL>` makes and names",
    )
    arguments = parser.parse_args()
    if arguments.instance == "preview" and not (arguments.page and arguments.plans_repo):
        parser.error("a preview needs --page and --plans-repo")
    backend = measured_backend(parser, arguments)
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
    link = {"kind": "document", "path": sample.document_path, "project_slug": sample.name}
    page.open(f"/?open={base64.urlsafe_b64encode(json.dumps(link).encode()).decode()}")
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


def create_session(backend: Backend, sessions_folder: Path, folder: Path, title: str, *, turn_count: int) -> None:
    """Start a session and write *turn_count* finished turns into its file."""
    thread = backend.request("POST", "/api/threads", body={"cwd": str(folder), "title": title}).json()
    # Answered by the running agent: from then on it writes nothing into the file until it gets a message
    backend.request("GET", f"/api/threads/{thread['threadId']}/commands")
    file = next(sessions_folder.rglob(f"*_{thread['harnessSessionId']}.jsonl"))
    last_entry = json.loads(file.read_text().splitlines()[-1])
    with file.open("a") as session:
        session.writelines(f"{json.dumps(entry)}\n" for entry in session_entries(last_entry["id"], turn_count))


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
