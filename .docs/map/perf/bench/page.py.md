# `perf/bench/page.py`

Benchmark that drives the web app in a headless browser, on desktop and phone, to measure what users wait for.

It clicks and types through the app and then reports the page's own performance records per device. The run fails when an expected record is missing, a round stops or the backend refuses a batch of records. Its browser driver also serves the canvas benchmark.

Consumes:
- The `agent-browser` command, a running local backend and a task card on the main checkout's factory board
- The frontend's labels, data attributes and keyboard shortcuts
- Pi's session file format, to write a long session by hand

Provides:
- A browser report per device and the cost of recording itself, limit 1 ms per interaction
- A headless browser tab driven by real mouse and key events, with a chosen viewport and pixel ratio and its DevTools address, which the canvas benchmark builds on
- Mounting a folder, showing a project in the sidebar and restoring settings, shared with the canvas benchmark

Invariants:
- The sample repository, project, chat and sessions are removed afterwards, also on failure, and changed settings are restored

Facts:
- A change of UI labels or shortcuts breaks steps; a new interaction has to be added to the expected step lists
- Each round sends three prompts to a real model, two on desktop and one on the phone
- A preview needs `--page` and `--plans-repo`
- A `--plans-repo` other than the main checkout is mounted for the run below the board's repository: a preview's copy has the same name, and the run takes the last sidebar row of that name; one mounted before is mounted again afterwards
- The sample repository's `.agents/place.md` turns worktrees off: else the first message asks how to set the repository up and `send` counts until the answer
- Neovim draws a file as a picture and keeps every key while focused: the run waits for its focus instead of the text and blurs it before opening a new tab
- Another agent's browser on the same instance counts as part of the run
- Clicks wait until the target rests and is on top, so a sliding menu does not put another row under the pointer

## Directory

- [`perf/bench/`](../bench.md)

## Imports

- [`perf/bench/common.py`](common.py.md)
- [`perf/bench/open_session.py`](open_session.py.md)
- [`perf/browser_report.py`](../browser_report.py.md)
- [`perf/recorder.py`](../recorder.py.md)
- [`perf/report_parts.py`](../report_parts.py.md)
- [`perf/store.py`](../store.py.md)

## Imported by

- [`perf/bench/canvas.py`](canvas.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DESKTOP_SIZE`](#interface-DESKTOP_SIZE) | constant | ×1 | ×1 |  | `perf/bench/page.py:44` |
| [`PHONE_SIZE`](#interface-PHONE_SIZE) | constant | ×1 | ×1 |  | `perf/bench/page.py:45` |
| [`Page`](#interface-Page) | class | ×1 | ×3 | One browser tab, driven by real mouse and key events. | `perf/bench/page.py:171-258` |
| [`mount`](#interface-mount) | function | ×1 | ×1 |  | `perf/bench/page.py:563-565` |
| [`restore_settings`](#interface-restore_settings) | function | ×1 | ×1 | Undo what using the page changed, as the last used model; null resets a setting that was not set before. | `perf/bench/page.py:657-660` |
| [`show_in_sidebar`](#interface-show_in_sidebar) | function | ×1 | ×1 | Open the sidebar and the files of *project* in it, where a round before did not leave them open. | `perf/bench/page.py:481-487` |
| [`ANSWER_TIMEOUT_SECONDS`](#interface-ANSWER_TIMEOUT_SECONDS) | constant | ×0 | ×0 |  | `perf/bench/page.py:47` |
| [`CENTER_AT_REST`](#interface-CENTER_AT_REST) | constant | ×0 | ×0 |  | `perf/bench/page.py:72-87` |
| [`CHANGED_FILE_COUNT`](#interface-CHANGED_FILE_COUNT) | constant | ×0 | ×0 |  | `perf/bench/page.py:61` |
| [`CHAT_PAIRS`](#interface-CHAT_PAIRS) | constant | ×0 | ×0 |  | `perf/bench/page.py:59` |
| [`DESKTOP_STEPS`](#interface-DESKTOP_STEPS) | constant | ×0 | ×0 |  | `perf/bench/page.py:90-109` |
| [`DEVICES`](#interface-DEVICES) | constant | ×0 | ×0 |  | `perf/bench/page.py:42` |
| [`DEVICE_COLUMN`](#interface-DEVICE_COLUMN) | constant | ×0 | ×0 |  | `perf/bench/page.py:43` |
| [`EXPECTED_RECORDS`](#interface-EXPECTED_RECORDS) | constant | ×0 | ×0 |  | `perf/bench/page.py:144-154` |
| [`ExpectedRecord`](#interface-ExpectedRecord) | class | ×0 | ×0 | A record that must arrive; `name` None: any of the area. | `perf/bench/page.py:132-140` |
| [`FILE_COUNT`](#interface-FILE_COUNT) | constant | ×0 | ×0 |  | `perf/bench/page.py:60` |
| [`FIRST_QUESTION`](#interface-FIRST_QUESTION) | constant | ×0 | ×0 |  | `perf/bench/page.py:64` |
| [`LAST_CHAT_QUESTION`](#interface-LAST_CHAT_QUESTION) | constant | ×0 | ×0 |  | `perf/bench/page.py:66` |
| [`LAST_QUESTION`](#interface-LAST_QUESTION) | constant | ×0 | ×0 |  | `perf/bench/page.py:65` |
| [`LONG_SESSION_TURNS`](#interface-LONG_SESSION_TURNS) | constant | ×0 | ×0 |  | `perf/bench/page.py:56` |
| [`MOUNTS_PATH`](#interface-MOUNTS_PATH) | constant | ×0 | ×0 |  | `perf/bench/page.py:41` |
| [`NEOVIM_IN_FOCUS`](#interface-NEOVIM_IN_FOCUS) | constant | ×0 | ×0 |  | `perf/bench/page.py:272` |
| [`OPENED_FILE`](#interface-OPENED_FILE) | constant | ×0 | ×0 |  | `perf/bench/page.py:62` |
| [`PHONE_STEPS`](#interface-PHONE_STEPS) | constant | ×0 | ×0 |  | `perf/bench/page.py:110-123` |
| [`PICKER_PREVIEW`](#interface-PICKER_PREVIEW) | constant | ×0 | ×0 |  | `perf/bench/page.py:67-70` |
| [`PROMPT`](#interface-PROMPT) | constant | ×0 | ×0 |  | `perf/bench/page.py:88` |
| [`PageError`](#interface-PageError) | class | ×0 | ×0 | The page did not do what a step of the run waited for. | `perf/bench/page.py:128-129` |
| [`RECORDING_LIMIT_MS`](#interface-RECORDING_LIMIT_MS) | constant | ×0 | ×0 |  | `perf/bench/page.py:53` |
| [`RECORDS_QUIET_SECONDS`](#interface-RECORDS_QUIET_SECONDS) | constant | ×0 | ×0 |  | `perf/bench/page.py:50` |
| [`RECORDS_TIMEOUT_SECONDS`](#interface-RECORDS_TIMEOUT_SECONDS) | constant | ×0 | ×0 |  | `perf/bench/page.py:48` |
| [`SCROLL_STEPS`](#interface-SCROLL_STEPS) | constant | ×0 | ×0 |  | `perf/bench/page.py:51` |
| [`SCROLL_STEP_PX`](#interface-SCROLL_STEP_PX) | constant | ×0 | ×0 |  | `perf/bench/page.py:52` |
| [`SEARCHED_WORD`](#interface-SEARCHED_WORD) | constant | ×0 | ×0 |  | `perf/bench/page.py:63` |
| [`STEP_TIMEOUT_SECONDS`](#interface-STEP_TIMEOUT_SECONDS) | constant | ×0 | ×0 |  | `perf/bench/page.py:46` |
| [`Sample`](#interface-Sample) | class | ×0 | ×0 | What the run made for itself in the measured instance. | `perf/bench/page.py:158-168` |
| [`TOOL_CALLS_PER_TURN`](#interface-TOOL_CALLS_PER_TURN) | constant | ×0 | ×0 |  | `perf/bench/page.py:57` |
| [`TOOL_OUTPUT_LINES`](#interface-TOOL_OUTPUT_LINES) | constant | ×0 | ×0 |  | `perf/bench/page.py:58` |
| [`answer_text`](#interface-answer_text) | function | ×0 | ×0 |  | `perf/bench/page.py:632-636` |
| [`assistant_message`](#interface-assistant_message) | function | ×0 | ×0 |  | `perf/bench/page.py:621-625` |
| [`create_chat`](#interface-create_chat) | function | ×0 | ×0 |  | `perf/bench/page.py:572-578` |
| [`create_repository`](#interface-create_repository) | function | ×0 | ×0 | Make a git repository of `FILE_COUNT` files, of which `CHANGED_FILE_COUNT` have uncommitted changes. | `perf/bench/page.py:543-560` |
| [`create_session`](#interface-create_session) | function | ×0 | ×0 | Start a session and write *turn_count* finished turns into its file. | `perf/bench/page.py:581-589` |
| [`delete_sessions`](#interface-delete_sessions) | function | ×0 | ×0 | Delete the sessions the run and its pages started: *name* is in their title or in their folder. | `perf/bench/page.py:650-654` |
| [`document_heading`](#interface-document_heading) | function | ×0 | ×0 |  | `perf/bench/page.py:494-495` |
| [`document_name`](#interface-document_name) | function | ×0 | ×0 |  | `perf/bench/page.py:490-491` |
| [`main`](#interface-main) | function | ×0 | ×0 |  | `perf/bench/page.py:275-304` |
| [`missing_records`](#interface-missing_records) | function | ×0 | ×0 |  | `perf/bench/page.py:727-730` |
| [`open_new_tab`](#interface-open_new_tab) | function | ×0 | ×0 |  | `perf/bench/page.py:439-443` |
| [`open_phone_board`](#interface-open_phone_board) | function | ×0 | ×0 |  | `perf/bench/page.py:466-469` |
| [`open_plans`](#interface-open_plans) | function | ×0 | ×0 | Open all plans of *project* from its row in the sidebar, then their graph, and close both for the next round. | `perf/bench/page.py:378-390` |
| [`pi_sessions_folder`](#interface-pi_sessions_folder) | function | ×0 | ×0 | Where the engine of *backend* keeps its session files: a preview runs one of its own. | `perf/bench/page.py:639-642` |
| [`pick`](#interface-pick) | function | ×0 | ×0 |  | `perf/bench/page.py:459-463` |
| [`raw_line`](#interface-raw_line) | function | ×0 | ×0 | The raw record line of one stored row. | `perf/bench/page.py:719-724` |
| [`recording_cost`](#interface-recording_cost) | function | ×0 | ×0 | What the recording itself took of the page's main thread, against its limit. | `perf/bench/page.py:739-751` |
| [`recording_source`](#interface-recording_source) | function | ×0 | ×0 | The name of the raw record file `backend` writes. | `perf/bench/page.py:663-674` |
| [`records_of_run`](#interface-records_of_run) | function | ×0 | ×0 | The records of the run's pages and, for the split of a wait, those of every process under their traces. | `perf/bench/page.py:688-693` |
| [`records_read_from`](#interface-records_read_from) | function | ×0 | ×0 |  | `perf/bench/page.py:707-716` |
| [`refused_batches`](#interface-refused_batches) | function | ×0 | ×0 |  | `perf/bench/page.py:733-736` |
| [`report`](#interface-report) | function | ×0 | ×0 | The browser report of `records` alone. | `perf/bench/page.py:696-703` |
| [`run_desktop`](#interface-run_desktop) | function | ×0 | ×0 |  | `perf/bench/page.py:322-375` |
| [`run_phone`](#interface-run_phone) | function | ×0 | ×0 |  | `perf/bench/page.py:393-436` |
| [`run_rounds`](#interface-run_rounds) | function | ×0 | ×0 | Go through every interaction *round_count* times on desktop and phone; what failed, a line each. | `perf/bench/page.py:307-319` |
| [`sample_content`](#interface-sample_content) | function | ×0 | ×0 | Make what the run opens and writes into, and take all of it away again. | `perf/bench/page.py:499-540` |
| [`send_prompt`](#interface-send_prompt) | function | ×0 | ×0 | Send `PROMPT` and wait until the answer ended. | `perf/bench/page.py:472-478` |
| [`session_entries`](#interface-session_entries) | function | ×0 | ×0 | The session file entries of `turn_count` turns, chained after `parent_id`. | `perf/bench/page.py:592-605` |
| [`sidebar_name`](#interface-sidebar_name) | function | ×0 | ×0 |  | `perf/bench/page.py:645-647` |
| [`text_block`](#interface-text_block) | function | ×0 | ×0 |  | `perf/bench/page.py:628-629` |
| [`turn_messages`](#interface-turn_messages) | function | ×0 | ×0 | A question, `TOOL_CALLS_PER_TURN` tool calls with their output, and the answer. | `perf/bench/page.py:608-618` |
| [`unmount`](#interface-unmount) | function | ×0 | ×0 |  | `perf/bench/page.py:568-569` |
| [`use_picker`](#interface-use_picker) | function | ×0 | ×0 | Open a picker, wait for its preview, search in it and close it. | `perf/bench/page.py:446-456` |
| [`wait_for_records`](#interface-wait_for_records) | function | ×0 | ×0 | Wait until the measured backend stored what the pages sent last. | `perf/bench/page.py:677-685` |

<a id="interface-DESKTOP_SIZE"></a>

**`DESKTOP_SIZE`** · `perf/bench/page.py:44` · constant · ×1 files · ×1 uses

```python
DESKTOP_SIZE
```

<a id="interface-PHONE_SIZE"></a>

**`PHONE_SIZE`** · `perf/bench/page.py:45` · constant · ×1 files · ×1 uses

```python
PHONE_SIZE
```

<a id="interface-Page"></a>

**`Page`** · `perf/bench/page.py:171-258` · class · ×1 files · ×3 uses

```python
class Page
```

One browser tab, driven by real mouse and key events.

<a id="interface-mount"></a>

**`mount`** · `perf/bench/page.py:563-565` · function · ×1 files · ×1 uses

```python
def mount(backend: Backend, folder: Path, cleanup: ExitStack) -> None
```

<a id="interface-restore_settings"></a>

**`restore_settings`** · `perf/bench/page.py:657-660` · function · ×1 files · ×1 uses

```python
def restore_settings(backend: Backend, settings: Mapping[str, object]) -> None
```

Undo what using the page changed, as the last used model; null resets a setting that was not set before.

<a id="interface-show_in_sidebar"></a>

**`show_in_sidebar`** · `perf/bench/page.py:481-487` · function · ×1 files · ×1 uses

```python
def show_in_sidebar(page: Page, project: str) -> None
```

Open the sidebar and the files of *project* in it, where a round before did not leave them open.

<a id="interface-ANSWER_TIMEOUT_SECONDS"></a>

**`ANSWER_TIMEOUT_SECONDS`** · `perf/bench/page.py:47` · constant · ×0 files · ×0 uses

```python
ANSWER_TIMEOUT_SECONDS
```

<a id="interface-CENTER_AT_REST"></a>

**`CENTER_AT_REST`** · `perf/bench/page.py:72-87` · constant · ×0 files · ×0 uses

```python
CENTER_AT_REST
```

<a id="interface-CHANGED_FILE_COUNT"></a>

**`CHANGED_FILE_COUNT`** · `perf/bench/page.py:61` · constant · ×0 files · ×0 uses

```python
CHANGED_FILE_COUNT
```

<a id="interface-CHAT_PAIRS"></a>

**`CHAT_PAIRS`** · `perf/bench/page.py:59` · constant · ×0 files · ×0 uses

```python
CHAT_PAIRS
```

<a id="interface-DESKTOP_STEPS"></a>

**`DESKTOP_STEPS`** · `perf/bench/page.py:90-109` · constant · ×0 files · ×0 uses

```python
DESKTOP_STEPS
```

<a id="interface-DEVICES"></a>

**`DEVICES`** · `perf/bench/page.py:42` · constant · ×0 files · ×0 uses

```python
DEVICES
```

<a id="interface-DEVICE_COLUMN"></a>

**`DEVICE_COLUMN`** · `perf/bench/page.py:43` · constant · ×0 files · ×0 uses

```python
DEVICE_COLUMN
```

<a id="interface-EXPECTED_RECORDS"></a>

**`EXPECTED_RECORDS`** · `perf/bench/page.py:144-154` · constant · ×0 files · ×0 uses

```python
EXPECTED_RECORDS
```

<a id="interface-ExpectedRecord"></a>

**`ExpectedRecord`** · `perf/bench/page.py:132-140` · class · ×0 files · ×0 uses

```python
class ExpectedRecord(NamedTuple)
```

A record that must arrive; `name` None: any of the area.

<a id="interface-FILE_COUNT"></a>

**`FILE_COUNT`** · `perf/bench/page.py:60` · constant · ×0 files · ×0 uses

```python
FILE_COUNT
```

<a id="interface-FIRST_QUESTION"></a>

**`FIRST_QUESTION`** · `perf/bench/page.py:64` · constant · ×0 files · ×0 uses

```python
FIRST_QUESTION
```

<a id="interface-LAST_CHAT_QUESTION"></a>

**`LAST_CHAT_QUESTION`** · `perf/bench/page.py:66` · constant · ×0 files · ×0 uses

```python
LAST_CHAT_QUESTION
```

<a id="interface-LAST_QUESTION"></a>

**`LAST_QUESTION`** · `perf/bench/page.py:65` · constant · ×0 files · ×0 uses

```python
LAST_QUESTION
```

<a id="interface-LONG_SESSION_TURNS"></a>

**`LONG_SESSION_TURNS`** · `perf/bench/page.py:56` · constant · ×0 files · ×0 uses

```python
LONG_SESSION_TURNS
```

<a id="interface-MOUNTS_PATH"></a>

**`MOUNTS_PATH`** · `perf/bench/page.py:41` · constant · ×0 files · ×0 uses

```python
MOUNTS_PATH
```

<a id="interface-NEOVIM_IN_FOCUS"></a>

**`NEOVIM_IN_FOCUS`** · `perf/bench/page.py:272` · constant · ×0 files · ×0 uses

```python
NEOVIM_IN_FOCUS
```

<a id="interface-OPENED_FILE"></a>

**`OPENED_FILE`** · `perf/bench/page.py:62` · constant · ×0 files · ×0 uses

```python
OPENED_FILE
```

<a id="interface-PHONE_STEPS"></a>

**`PHONE_STEPS`** · `perf/bench/page.py:110-123` · constant · ×0 files · ×0 uses

```python
PHONE_STEPS
```

<a id="interface-PICKER_PREVIEW"></a>

**`PICKER_PREVIEW`** · `perf/bench/page.py:67-70` · constant · ×0 files · ×0 uses

```python
PICKER_PREVIEW
```

<a id="interface-PROMPT"></a>

**`PROMPT`** · `perf/bench/page.py:88` · constant · ×0 files · ×0 uses

```python
PROMPT
```

<a id="interface-PageError"></a>

**`PageError`** · `perf/bench/page.py:128-129` · class · ×0 files · ×0 uses

```python
class PageError(RuntimeError)
```

The page did not do what a step of the run waited for.

<a id="interface-RECORDING_LIMIT_MS"></a>

**`RECORDING_LIMIT_MS`** · `perf/bench/page.py:53` · constant · ×0 files · ×0 uses

```python
RECORDING_LIMIT_MS
```

<a id="interface-RECORDS_QUIET_SECONDS"></a>

**`RECORDS_QUIET_SECONDS`** · `perf/bench/page.py:50` · constant · ×0 files · ×0 uses

```python
RECORDS_QUIET_SECONDS
```

<a id="interface-RECORDS_TIMEOUT_SECONDS"></a>

**`RECORDS_TIMEOUT_SECONDS`** · `perf/bench/page.py:48` · constant · ×0 files · ×0 uses

```python
RECORDS_TIMEOUT_SECONDS
```

<a id="interface-SCROLL_STEPS"></a>

**`SCROLL_STEPS`** · `perf/bench/page.py:51` · constant · ×0 files · ×0 uses

```python
SCROLL_STEPS
```

<a id="interface-SCROLL_STEP_PX"></a>

**`SCROLL_STEP_PX`** · `perf/bench/page.py:52` · constant · ×0 files · ×0 uses

```python
SCROLL_STEP_PX
```

<a id="interface-SEARCHED_WORD"></a>

**`SEARCHED_WORD`** · `perf/bench/page.py:63` · constant · ×0 files · ×0 uses

```python
SEARCHED_WORD
```

<a id="interface-STEP_TIMEOUT_SECONDS"></a>

**`STEP_TIMEOUT_SECONDS`** · `perf/bench/page.py:46` · constant · ×0 files · ×0 uses

```python
STEP_TIMEOUT_SECONDS
```

<a id="interface-Sample"></a>

**`Sample`** · `perf/bench/page.py:158-168` · class · ×0 files · ×0 uses

```python
class Sample
```

What the run made for itself in the measured instance.

<a id="interface-TOOL_CALLS_PER_TURN"></a>

**`TOOL_CALLS_PER_TURN`** · `perf/bench/page.py:57` · constant · ×0 files · ×0 uses

```python
TOOL_CALLS_PER_TURN
```

<a id="interface-TOOL_OUTPUT_LINES"></a>

**`TOOL_OUTPUT_LINES`** · `perf/bench/page.py:58` · constant · ×0 files · ×0 uses

```python
TOOL_OUTPUT_LINES
```

<a id="interface-answer_text"></a>

**`answer_text`** · `perf/bench/page.py:632-636` · function · ×0 files · ×0 uses

```python
def answer_text(number: int) -> str
```

<a id="interface-assistant_message"></a>

**`assistant_message`** · `perf/bench/page.py:621-625` · function · ×0 files · ×0 uses

```python
def assistant_message(block: JsonObject, stop_reason: str) -> JsonObject
```

<a id="interface-create_chat"></a>

**`create_chat`** · `perf/bench/page.py:572-578` · function · ×0 files · ×0 uses

```python
def create_chat(backend: Backend, name: str, title: str, cleanup: ExitStack) -> None
```

<a id="interface-create_repository"></a>

**`create_repository`** · `perf/bench/page.py:543-560` · function · ×0 files · ×0 uses

```python
def create_repository(folder: Path, cleanup: ExitStack) -> None
```

Make a git repository of `FILE_COUNT` files, of which `CHANGED_FILE_COUNT` have uncommitted changes.

<a id="interface-create_session"></a>

**`create_session`** · `perf/bench/page.py:581-589` · function · ×0 files · ×0 uses

```python
def create_session(backend: Backend, sessions_folder: Path, folder: Path, title: str, *, turn_count: int) -> None
```

Start a session and write *turn_count* finished turns into its file.

<a id="interface-delete_sessions"></a>

**`delete_sessions`** · `perf/bench/page.py:650-654` · function · ×0 files · ×0 uses

```python
def delete_sessions(backend: Backend, name: str) -> None
```

Delete the sessions the run and its pages started: *name* is in their title or in their folder.

<a id="interface-document_heading"></a>

**`document_heading`** · `perf/bench/page.py:494-495` · function · ×0 files · ×0 uses

```python
def document_heading(sample_name: str) -> str
```

<a id="interface-document_name"></a>

**`document_name`** · `perf/bench/page.py:490-491` · function · ×0 files · ×0 uses

```python
def document_name(sample_name: str) -> str
```

<a id="interface-main"></a>

**`main`** · `perf/bench/page.py:275-304` · function · ×0 files · ×0 uses

```python
def main() -> None
```

<a id="interface-missing_records"></a>

**`missing_records`** · `perf/bench/page.py:727-730` · function · ×0 files · ×0 uses

```python
def missing_records(records: pl.DataFrame) -> list[str]
```

<a id="interface-open_new_tab"></a>

**`open_new_tab`** · `perf/bench/page.py:439-443` · function · ×0 files · ×0 uses

```python
def open_new_tab(page: Page) -> None
```

<a id="interface-open_phone_board"></a>

**`open_phone_board`** · `perf/bench/page.py:466-469` · function · ×0 files · ×0 uses

```python
def open_phone_board(page: Page) -> None
```

<a id="interface-open_plans"></a>

**`open_plans`** · `perf/bench/page.py:378-390` · function · ×0 files · ×0 uses

```python
def open_plans(page: Page, project: str) -> None
```

Open all plans of *project* from its row in the sidebar, then their graph, and close both for the next round.

<a id="interface-pi_sessions_folder"></a>

**`pi_sessions_folder`** · `perf/bench/page.py:639-642` · function · ×0 files · ×0 uses

```python
def pi_sessions_folder(backend: Backend) -> Path
```

Where the engine of *backend* keeps its session files: a preview runs one of its own.

<a id="interface-pick"></a>

**`pick`** · `perf/bench/page.py:459-463` · function · ×0 files · ×0 uses

```python
def pick(page: Page, key: str, title: str) -> None
```

<a id="interface-raw_line"></a>

**`raw_line`** · `perf/bench/page.py:719-724` · function · ×0 files · ×0 uses

```python
def raw_line(at: datetime, detail: str | None, **columns: object) -> str
```

The raw record line of one stored row.

<a id="interface-recording_cost"></a>

**`recording_cost`** · `perf/bench/page.py:739-751` · function · ×0 files · ×0 uses

```python
def recording_cost(records: pl.DataFrame) -> str
```

What the recording itself took of the page's main thread, against its limit.

<a id="interface-recording_source"></a>

**`recording_source`** · `perf/bench/page.py:663-674` · function · ×0 files · ×0 uses

```python
def recording_source(backend: Backend) -> str
```

The name of the raw record file `backend` writes.

<a id="interface-records_of_run"></a>

**`records_of_run`** · `perf/bench/page.py:688-693` · function · ×0 files · ×0 uses

```python
def records_of_run(source: str, started_at: datetime, instance: str) -> pl.DataFrame
```

The records of the run's pages and, for the split of a wait, those of every process under their traces.

<a id="interface-records_read_from"></a>

**`records_read_from`** · `perf/bench/page.py:707-716` · function · ×0 files · ×0 uses

```python
def records_read_from(folder: str) -> Iterator[None]
```

<a id="interface-refused_batches"></a>

**`refused_batches`** · `perf/bench/page.py:733-736` · function · ×0 files · ×0 uses

```python
def refused_batches(records: pl.DataFrame) -> list[str]
```

<a id="interface-report"></a>

**`report`** · `perf/bench/page.py:696-703` · function · ×0 files · ×0 uses

```python
def report(records: pl.DataFrame, started_at: datetime, instance: str) -> str
```

The browser report of `records` alone.

<a id="interface-run_desktop"></a>

**`run_desktop`** · `perf/bench/page.py:322-375` · function · ×0 files · ×0 uses

```python
def run_desktop(page: Page, sample: Sample) -> None
```

<a id="interface-run_phone"></a>

**`run_phone`** · `perf/bench/page.py:393-436` · function · ×0 files · ×0 uses

```python
def run_phone(page: Page, sample: Sample) -> None
```

<a id="interface-run_rounds"></a>

**`run_rounds`** · `perf/bench/page.py:307-319` · function · ×0 files · ×0 uses

```python
def run_rounds(page_url: str, sample: Sample, round_count: int) -> list[str]
```

Go through every interaction *round_count* times on desktop and phone; what failed, a line each.

<a id="interface-sample_content"></a>

**`sample_content`** · `perf/bench/page.py:499-540` · function · ×0 files · ×0 uses

```python
def sample_content(backend: Backend, plans_repo: Path) -> Iterator[Sample]
```

Make what the run opens and writes into, and take all of it away again.

<a id="interface-send_prompt"></a>

**`send_prompt`** · `perf/bench/page.py:472-478` · function · ×0 files · ×0 uses

```python
def send_prompt(page: Page) -> None
```

Send `PROMPT` and wait until the answer ended.

<a id="interface-session_entries"></a>

**`session_entries`** · `perf/bench/page.py:592-605` · function · ×0 files · ×0 uses

```python
def session_entries(parent_id: str, turn_count: int) -> Iterator[JsonObject]
```

The session file entries of `turn_count` turns, chained after `parent_id`.

<a id="interface-sidebar_name"></a>

**`sidebar_name`** · `perf/bench/page.py:645-647` · function · ×0 files · ×0 uses

```python
def sidebar_name(backend: Backend, repo: Path) -> str
```

<a id="interface-text_block"></a>

**`text_block`** · `perf/bench/page.py:628-629` · function · ×0 files · ×0 uses

```python
def text_block(text: str) -> JsonObject
```

<a id="interface-turn_messages"></a>

**`turn_messages`** · `perf/bench/page.py:608-618` · function · ×0 files · ×0 uses

```python
def turn_messages(number: int) -> Iterator[JsonObject]
```

A question, `TOOL_CALLS_PER_TURN` tool calls with their output, and the answer.

<a id="interface-unmount"></a>

**`unmount`** · `perf/bench/page.py:568-569` · function · ×0 files · ×0 uses

```python
def unmount(backend: Backend, folder: Path) -> None
```

<a id="interface-use_picker"></a>

**`use_picker`** · `perf/bench/page.py:446-456` · function · ×0 files · ×0 uses

```python
def use_picker(page: Page, key: str, *, search: str = "", has_preview: bool = True) -> None
```

Open a picker, wait for its preview, search in it and close it.

<a id="interface-wait_for_records"></a>

**`wait_for_records`** · `perf/bench/page.py:677-685` · function · ×0 files · ×0 uses

```python
def wait_for_records(source: str) -> None
```

Wait until the measured backend stored what the pages sent last.
