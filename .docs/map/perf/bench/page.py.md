# `perf/bench/page.py`

Drives a headless browser through what a user waits for and reports what the page recorded of it.

## Directory

- [`perf/bench/`](../bench.md)

## Imports

- [`perf/bench/common.py`](common.py.md)
- [`perf/bench/open_session.py`](open_session.py.md)
- [`perf/browser_report.py`](../browser_report.py.md)
- [`perf/recorder.py`](../recorder.py.md)
- [`perf/report.py`](../report.py.md)
- [`perf/store.py`](../store.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ANSWER_TIMEOUT_SECONDS`](#interface-ANSWER_TIMEOUT_SECONDS) | constant | ×0 | ×0 |  | `perf/bench/page.py:50` |
| [`CENTER_AT_REST`](#interface-CENTER_AT_REST) | constant | ×0 | ×0 |  | `perf/bench/page.py:76-91` |
| [`CHANGED_FILE_COUNT`](#interface-CHANGED_FILE_COUNT) | constant | ×0 | ×0 |  | `perf/bench/page.py:64` |
| [`CHAT_PAIRS`](#interface-CHAT_PAIRS) | constant | ×0 | ×0 |  | `perf/bench/page.py:62` |
| [`DESKTOP_SIZE`](#interface-DESKTOP_SIZE) | constant | ×0 | ×0 |  | `perf/bench/page.py:47` |
| [`DESKTOP_STEPS`](#interface-DESKTOP_STEPS) | constant | ×0 | ×0 |  | `perf/bench/page.py:94-113` |
| [`DEVICES`](#interface-DEVICES) | constant | ×0 | ×0 |  | `perf/bench/page.py:45` |
| [`DEVICE_COLUMN`](#interface-DEVICE_COLUMN) | constant | ×0 | ×0 |  | `perf/bench/page.py:46` |
| [`EXPECTED_RECORDS`](#interface-EXPECTED_RECORDS) | constant | ×0 | ×0 |  | `perf/bench/page.py:148-158` |
| [`ExpectedRecord`](#interface-ExpectedRecord) | class | ×0 | ×0 | A record that must arrive; `name` None: any of the area. | `perf/bench/page.py:136-144` |
| [`FILE_COUNT`](#interface-FILE_COUNT) | constant | ×0 | ×0 |  | `perf/bench/page.py:63` |
| [`FIRST_QUESTION`](#interface-FIRST_QUESTION) | constant | ×0 | ×0 |  | `perf/bench/page.py:67` |
| [`LAST_CHAT_QUESTION`](#interface-LAST_CHAT_QUESTION) | constant | ×0 | ×0 |  | `perf/bench/page.py:69` |
| [`LAST_QUESTION`](#interface-LAST_QUESTION) | constant | ×0 | ×0 |  | `perf/bench/page.py:68` |
| [`LONG_SESSION_TURNS`](#interface-LONG_SESSION_TURNS) | constant | ×0 | ×0 |  | `perf/bench/page.py:59` |
| [`MOUNTS_PATH`](#interface-MOUNTS_PATH) | constant | ×0 | ×0 |  | `perf/bench/page.py:44` |
| [`OPENED_FILE`](#interface-OPENED_FILE) | constant | ×0 | ×0 |  | `perf/bench/page.py:65` |
| [`PHONE_SIZE`](#interface-PHONE_SIZE) | constant | ×0 | ×0 |  | `perf/bench/page.py:48` |
| [`PHONE_STEPS`](#interface-PHONE_STEPS) | constant | ×0 | ×0 |  | `perf/bench/page.py:114-127` |
| [`PICKER_PREVIEW`](#interface-PICKER_PREVIEW) | constant | ×0 | ×0 |  | `perf/bench/page.py:71-74` |
| [`PROMPT`](#interface-PROMPT) | constant | ×0 | ×0 |  | `perf/bench/page.py:92` |
| [`Page`](#interface-Page) | class | ×0 | ×0 | One browser tab, driven by real mouse and key events. | `perf/bench/page.py:174-251` |
| [`PageError`](#interface-PageError) | class | ×0 | ×0 | The page did not do what a step of the run waited for. | `perf/bench/page.py:132-133` |
| [`RECORDING_LIMIT_MS`](#interface-RECORDING_LIMIT_MS) | constant | ×0 | ×0 |  | `perf/bench/page.py:56` |
| [`RECORDS_QUIET_SECONDS`](#interface-RECORDS_QUIET_SECONDS) | constant | ×0 | ×0 |  | `perf/bench/page.py:53` |
| [`RECORDS_TIMEOUT_SECONDS`](#interface-RECORDS_TIMEOUT_SECONDS) | constant | ×0 | ×0 |  | `perf/bench/page.py:51` |
| [`SCROLL_STEPS`](#interface-SCROLL_STEPS) | constant | ×0 | ×0 |  | `perf/bench/page.py:54` |
| [`SCROLL_STEP_PX`](#interface-SCROLL_STEP_PX) | constant | ×0 | ×0 |  | `perf/bench/page.py:55` |
| [`SEARCHED_WORD`](#interface-SEARCHED_WORD) | constant | ×0 | ×0 |  | `perf/bench/page.py:66` |
| [`STEP_TIMEOUT_SECONDS`](#interface-STEP_TIMEOUT_SECONDS) | constant | ×0 | ×0 |  | `perf/bench/page.py:49` |
| [`Sample`](#interface-Sample) | class | ×0 | ×0 | What the run made for itself in the measured instance. | `perf/bench/page.py:162-171` |
| [`TOOL_CALLS_PER_TURN`](#interface-TOOL_CALLS_PER_TURN) | constant | ×0 | ×0 |  | `perf/bench/page.py:60` |
| [`TOOL_OUTPUT_LINES`](#interface-TOOL_OUTPUT_LINES) | constant | ×0 | ×0 |  | `perf/bench/page.py:61` |
| [`answer_text`](#interface-answer_text) | function | ×0 | ×0 |  | `perf/bench/page.py:606-610` |
| [`assistant_message`](#interface-assistant_message) | function | ×0 | ×0 |  | `perf/bench/page.py:595-599` |
| [`create_chat`](#interface-create_chat) | function | ×0 | ×0 |  | `perf/bench/page.py:546-552` |
| [`create_repository`](#interface-create_repository) | function | ×0 | ×0 | Make a git repository of `FILE_COUNT` files, of which `CHANGED_FILE_COUNT` have uncommitted changes. | `perf/bench/page.py:521-534` |
| [`create_session`](#interface-create_session) | function | ×0 | ×0 | Start a session and write *turn_count* finished turns into its file. | `perf/bench/page.py:555-563` |
| [`delete_sessions`](#interface-delete_sessions) | function | ×0 | ×0 | Delete the sessions the run and its pages started: *name* is in their title or in their folder. | `perf/bench/page.py:624-628` |
| [`document_heading`](#interface-document_heading) | function | ×0 | ×0 |  | `perf/bench/page.py:475-476` |
| [`document_name`](#interface-document_name) | function | ×0 | ×0 |  | `perf/bench/page.py:471-472` |
| [`main`](#interface-main) | function | ×0 | ×0 |  | `perf/bench/page.py:263-292` |
| [`missing_records`](#interface-missing_records) | function | ×0 | ×0 |  | `perf/bench/page.py:701-704` |
| [`mount`](#interface-mount) | function | ×0 | ×0 |  | `perf/bench/page.py:537-539` |
| [`open_new_tab`](#interface-open_new_tab) | function | ×0 | ×0 |  | `perf/bench/page.py:422-424` |
| [`open_phone_board`](#interface-open_phone_board) | function | ×0 | ×0 |  | `perf/bench/page.py:447-450` |
| [`open_plans`](#interface-open_plans) | function | ×0 | ×0 | Open the plans of the session in front in the sidebar, and close them so that the next round has to read them anew. | `perf/bench/page.py:365-373` |
| [`pi_sessions_folder`](#interface-pi_sessions_folder) | function | ×0 | ×0 | Where the engine of *backend* keeps its session files: a preview runs one of its own. | `perf/bench/page.py:613-616` |
| [`pick`](#interface-pick) | function | ×0 | ×0 |  | `perf/bench/page.py:440-444` |
| [`raw_line`](#interface-raw_line) | function | ×0 | ×0 | A record as the recorder wrote it, from the columns the store made of it. | `perf/bench/page.py:693-698` |
| [`recording_cost`](#interface-recording_cost) | function | ×0 | ×0 | What the recording itself took of the page's main thread, against its limit. | `perf/bench/page.py:713-725` |
| [`recording_source`](#interface-recording_source) | function | ×0 | ×0 | The name of the raw file *backend* writes, found by a request that carries a trace of its own. | `perf/bench/page.py:637-648` |
| [`records_of_run`](#interface-records_of_run) | function | ×0 | ×0 | The records of the run's pages and, for the split of a wait, those of every process under their traces. | `perf/bench/page.py:662-667` |
| [`records_read_from`](#interface-records_read_from) | function | ×0 | ×0 |  | `perf/bench/page.py:681-690` |
| [`refused_batches`](#interface-refused_batches) | function | ×0 | ×0 | One bad record makes the backend refuse its whole batch, which the page drops without a word. | `perf/bench/page.py:707-710` |
| [`report`](#interface-report) | function | ×0 | ×0 | The browser report of *records* alone, read from a copy of them in a folder of their own. | `perf/bench/page.py:670-677` |
| [`restore_settings`](#interface-restore_settings) | function | ×0 | ×0 | Undo what using the page changed, as the last used model; null resets a setting that was not set before. | `perf/bench/page.py:631-634` |
| [`run_desktop`](#interface-run_desktop) | function | ×0 | ×0 |  | `perf/bench/page.py:310-362` |
| [`run_phone`](#interface-run_phone) | function | ×0 | ×0 |  | `perf/bench/page.py:376-419` |
| [`run_rounds`](#interface-run_rounds) | function | ×0 | ×0 | Go through every interaction *round_count* times on desktop and phone; what failed, a line each. | `perf/bench/page.py:295-307` |
| [`sample_content`](#interface-sample_content) | function | ×0 | ×0 | Make what the run opens and writes into, and take all of it away again. | `perf/bench/page.py:480-518` |
| [`send_prompt`](#interface-send_prompt) | function | ×0 | ×0 | Send `PROMPT` and wait until the answer ended. | `perf/bench/page.py:453-459` |
| [`session_entries`](#interface-session_entries) | function | ×0 | ×0 | The messages of *turn_count* turns, each after the one before, as `packages/harness-bridge/src/pi/sessionFile.ts` reads… | `perf/bench/page.py:566-579` |
| [`show_in_sidebar`](#interface-show_in_sidebar) | function | ×0 | ×0 | Open the sidebar and the files of *project* in it, where a round before did not leave them open. | `perf/bench/page.py:462-468` |
| [`sidebar_name`](#interface-sidebar_name) | function | ×0 | ×0 |  | `perf/bench/page.py:619-621` |
| [`text_block`](#interface-text_block) | function | ×0 | ×0 |  | `perf/bench/page.py:602-603` |
| [`turn_messages`](#interface-turn_messages) | function | ×0 | ×0 | A question, `TOOL_CALLS_PER_TURN` tool calls with their output, and the answer. | `perf/bench/page.py:582-592` |
| [`unmount`](#interface-unmount) | function | ×0 | ×0 |  | `perf/bench/page.py:542-543` |
| [`use_picker`](#interface-use_picker) | function | ×0 | ×0 | Open a picker, wait for its preview, search in it and close it. | `perf/bench/page.py:427-437` |
| [`wait_for_records`](#interface-wait_for_records) | function | ×0 | ×0 | Wait until the measured backend stored what the pages sent last. | `perf/bench/page.py:651-659` |

<a id="interface-ANSWER_TIMEOUT_SECONDS"></a>

**`ANSWER_TIMEOUT_SECONDS`** · `perf/bench/page.py:50` · constant · ×0 files · ×0 uses

```python
ANSWER_TIMEOUT_SECONDS
```

<a id="interface-CENTER_AT_REST"></a>

**`CENTER_AT_REST`** · `perf/bench/page.py:76-91` · constant · ×0 files · ×0 uses

```python
CENTER_AT_REST
```

<a id="interface-CHANGED_FILE_COUNT"></a>

**`CHANGED_FILE_COUNT`** · `perf/bench/page.py:64` · constant · ×0 files · ×0 uses

```python
CHANGED_FILE_COUNT
```

<a id="interface-CHAT_PAIRS"></a>

**`CHAT_PAIRS`** · `perf/bench/page.py:62` · constant · ×0 files · ×0 uses

```python
CHAT_PAIRS
```

<a id="interface-DESKTOP_SIZE"></a>

**`DESKTOP_SIZE`** · `perf/bench/page.py:47` · constant · ×0 files · ×0 uses

```python
DESKTOP_SIZE
```

<a id="interface-DESKTOP_STEPS"></a>

**`DESKTOP_STEPS`** · `perf/bench/page.py:94-113` · constant · ×0 files · ×0 uses

```python
DESKTOP_STEPS
```

<a id="interface-DEVICES"></a>

**`DEVICES`** · `perf/bench/page.py:45` · constant · ×0 files · ×0 uses

```python
DEVICES
```

<a id="interface-DEVICE_COLUMN"></a>

**`DEVICE_COLUMN`** · `perf/bench/page.py:46` · constant · ×0 files · ×0 uses

```python
DEVICE_COLUMN
```

<a id="interface-EXPECTED_RECORDS"></a>

**`EXPECTED_RECORDS`** · `perf/bench/page.py:148-158` · constant · ×0 files · ×0 uses

```python
EXPECTED_RECORDS
```

<a id="interface-ExpectedRecord"></a>

**`ExpectedRecord`** · `perf/bench/page.py:136-144` · class · ×0 files · ×0 uses

```python
class ExpectedRecord(NamedTuple)
```

A record that must arrive; `name` None: any of the area.

<a id="interface-FILE_COUNT"></a>

**`FILE_COUNT`** · `perf/bench/page.py:63` · constant · ×0 files · ×0 uses

```python
FILE_COUNT
```

<a id="interface-FIRST_QUESTION"></a>

**`FIRST_QUESTION`** · `perf/bench/page.py:67` · constant · ×0 files · ×0 uses

```python
FIRST_QUESTION
```

<a id="interface-LAST_CHAT_QUESTION"></a>

**`LAST_CHAT_QUESTION`** · `perf/bench/page.py:69` · constant · ×0 files · ×0 uses

```python
LAST_CHAT_QUESTION
```

<a id="interface-LAST_QUESTION"></a>

**`LAST_QUESTION`** · `perf/bench/page.py:68` · constant · ×0 files · ×0 uses

```python
LAST_QUESTION
```

<a id="interface-LONG_SESSION_TURNS"></a>

**`LONG_SESSION_TURNS`** · `perf/bench/page.py:59` · constant · ×0 files · ×0 uses

```python
LONG_SESSION_TURNS
```

<a id="interface-MOUNTS_PATH"></a>

**`MOUNTS_PATH`** · `perf/bench/page.py:44` · constant · ×0 files · ×0 uses

```python
MOUNTS_PATH
```

<a id="interface-OPENED_FILE"></a>

**`OPENED_FILE`** · `perf/bench/page.py:65` · constant · ×0 files · ×0 uses

```python
OPENED_FILE
```

<a id="interface-PHONE_SIZE"></a>

**`PHONE_SIZE`** · `perf/bench/page.py:48` · constant · ×0 files · ×0 uses

```python
PHONE_SIZE
```

<a id="interface-PHONE_STEPS"></a>

**`PHONE_STEPS`** · `perf/bench/page.py:114-127` · constant · ×0 files · ×0 uses

```python
PHONE_STEPS
```

<a id="interface-PICKER_PREVIEW"></a>

**`PICKER_PREVIEW`** · `perf/bench/page.py:71-74` · constant · ×0 files · ×0 uses

```python
PICKER_PREVIEW
```

<a id="interface-PROMPT"></a>

**`PROMPT`** · `perf/bench/page.py:92` · constant · ×0 files · ×0 uses

```python
PROMPT
```

<a id="interface-Page"></a>

**`Page`** · `perf/bench/page.py:174-251` · class · ×0 files · ×0 uses

```python
class Page
```

One browser tab, driven by real mouse and key events.

<a id="interface-PageError"></a>

**`PageError`** · `perf/bench/page.py:132-133` · class · ×0 files · ×0 uses

```python
class PageError(RuntimeError)
```

The page did not do what a step of the run waited for.

<a id="interface-RECORDING_LIMIT_MS"></a>

**`RECORDING_LIMIT_MS`** · `perf/bench/page.py:56` · constant · ×0 files · ×0 uses

```python
RECORDING_LIMIT_MS
```

<a id="interface-RECORDS_QUIET_SECONDS"></a>

**`RECORDS_QUIET_SECONDS`** · `perf/bench/page.py:53` · constant · ×0 files · ×0 uses

```python
RECORDS_QUIET_SECONDS
```

<a id="interface-RECORDS_TIMEOUT_SECONDS"></a>

**`RECORDS_TIMEOUT_SECONDS`** · `perf/bench/page.py:51` · constant · ×0 files · ×0 uses

```python
RECORDS_TIMEOUT_SECONDS
```

<a id="interface-SCROLL_STEPS"></a>

**`SCROLL_STEPS`** · `perf/bench/page.py:54` · constant · ×0 files · ×0 uses

```python
SCROLL_STEPS
```

<a id="interface-SCROLL_STEP_PX"></a>

**`SCROLL_STEP_PX`** · `perf/bench/page.py:55` · constant · ×0 files · ×0 uses

```python
SCROLL_STEP_PX
```

<a id="interface-SEARCHED_WORD"></a>

**`SEARCHED_WORD`** · `perf/bench/page.py:66` · constant · ×0 files · ×0 uses

```python
SEARCHED_WORD
```

<a id="interface-STEP_TIMEOUT_SECONDS"></a>

**`STEP_TIMEOUT_SECONDS`** · `perf/bench/page.py:49` · constant · ×0 files · ×0 uses

```python
STEP_TIMEOUT_SECONDS
```

<a id="interface-Sample"></a>

**`Sample`** · `perf/bench/page.py:162-171` · class · ×0 files · ×0 uses

```python
class Sample
```

What the run made for itself in the measured instance.

<a id="interface-TOOL_CALLS_PER_TURN"></a>

**`TOOL_CALLS_PER_TURN`** · `perf/bench/page.py:60` · constant · ×0 files · ×0 uses

```python
TOOL_CALLS_PER_TURN
```

<a id="interface-TOOL_OUTPUT_LINES"></a>

**`TOOL_OUTPUT_LINES`** · `perf/bench/page.py:61` · constant · ×0 files · ×0 uses

```python
TOOL_OUTPUT_LINES
```

<a id="interface-answer_text"></a>

**`answer_text`** · `perf/bench/page.py:606-610` · function · ×0 files · ×0 uses

```python
def answer_text(number: int) -> str
```

<a id="interface-assistant_message"></a>

**`assistant_message`** · `perf/bench/page.py:595-599` · function · ×0 files · ×0 uses

```python
def assistant_message(block: JsonObject, stop_reason: str) -> JsonObject
```

<a id="interface-create_chat"></a>

**`create_chat`** · `perf/bench/page.py:546-552` · function · ×0 files · ×0 uses

```python
def create_chat(backend: Backend, name: str, title: str, cleanup: ExitStack) -> None
```

<a id="interface-create_repository"></a>

**`create_repository`** · `perf/bench/page.py:521-534` · function · ×0 files · ×0 uses

```python
def create_repository(folder: Path, cleanup: ExitStack) -> None
```

Make a git repository of `FILE_COUNT` files, of which `CHANGED_FILE_COUNT` have uncommitted changes.

<a id="interface-create_session"></a>

**`create_session`** · `perf/bench/page.py:555-563` · function · ×0 files · ×0 uses

```python
def create_session(backend: Backend, sessions_folder: Path, folder: Path, title: str, *, turn_count: int) -> None
```

Start a session and write *turn_count* finished turns into its file.

<a id="interface-delete_sessions"></a>

**`delete_sessions`** · `perf/bench/page.py:624-628` · function · ×0 files · ×0 uses

```python
def delete_sessions(backend: Backend, name: str) -> None
```

Delete the sessions the run and its pages started: *name* is in their title or in their folder.

<a id="interface-document_heading"></a>

**`document_heading`** · `perf/bench/page.py:475-476` · function · ×0 files · ×0 uses

```python
def document_heading(sample_name: str) -> str
```

<a id="interface-document_name"></a>

**`document_name`** · `perf/bench/page.py:471-472` · function · ×0 files · ×0 uses

```python
def document_name(sample_name: str) -> str
```

<a id="interface-main"></a>

**`main`** · `perf/bench/page.py:263-292` · function · ×0 files · ×0 uses

```python
def main() -> None
```

<a id="interface-missing_records"></a>

**`missing_records`** · `perf/bench/page.py:701-704` · function · ×0 files · ×0 uses

```python
def missing_records(records: pl.DataFrame) -> list[str]
```

<a id="interface-mount"></a>

**`mount`** · `perf/bench/page.py:537-539` · function · ×0 files · ×0 uses

```python
def mount(backend: Backend, folder: Path, cleanup: ExitStack) -> None
```

<a id="interface-open_new_tab"></a>

**`open_new_tab`** · `perf/bench/page.py:422-424` · function · ×0 files · ×0 uses

```python
def open_new_tab(page: Page) -> None
```

<a id="interface-open_phone_board"></a>

**`open_phone_board`** · `perf/bench/page.py:447-450` · function · ×0 files · ×0 uses

```python
def open_phone_board(page: Page) -> None
```

<a id="interface-open_plans"></a>

**`open_plans`** · `perf/bench/page.py:365-373` · function · ×0 files · ×0 uses

```python
def open_plans(page: Page) -> None
```

Open the plans of the session in front in the sidebar, and close them so that the next round has to read them anew.

<a id="interface-pi_sessions_folder"></a>

**`pi_sessions_folder`** · `perf/bench/page.py:613-616` · function · ×0 files · ×0 uses

```python
def pi_sessions_folder(backend: Backend) -> Path
```

Where the engine of *backend* keeps its session files: a preview runs one of its own.

<a id="interface-pick"></a>

**`pick`** · `perf/bench/page.py:440-444` · function · ×0 files · ×0 uses

```python
def pick(page: Page, key: str, title: str) -> None
```

<a id="interface-raw_line"></a>

**`raw_line`** · `perf/bench/page.py:693-698` · function · ×0 files · ×0 uses

```python
def raw_line(at: datetime, detail: str | None, **columns: object) -> str
```

A record as the recorder wrote it, from the columns the store made of it.

<a id="interface-recording_cost"></a>

**`recording_cost`** · `perf/bench/page.py:713-725` · function · ×0 files · ×0 uses

```python
def recording_cost(records: pl.DataFrame) -> str
```

What the recording itself took of the page's main thread, against its limit.

<a id="interface-recording_source"></a>

**`recording_source`** · `perf/bench/page.py:637-648` · function · ×0 files · ×0 uses

```python
def recording_source(backend: Backend) -> str
```

The name of the raw file *backend* writes, found by a request that carries a trace of its own.

<a id="interface-records_of_run"></a>

**`records_of_run`** · `perf/bench/page.py:662-667` · function · ×0 files · ×0 uses

```python
def records_of_run(source: str, started_at: datetime, instance: str) -> pl.DataFrame
```

The records of the run's pages and, for the split of a wait, those of every process under their traces.

<a id="interface-records_read_from"></a>

**`records_read_from`** · `perf/bench/page.py:681-690` · function · ×0 files · ×0 uses

```python
def records_read_from(folder: str) -> Iterator[None]
```

<a id="interface-refused_batches"></a>

**`refused_batches`** · `perf/bench/page.py:707-710` · function · ×0 files · ×0 uses

```python
def refused_batches(records: pl.DataFrame) -> list[str]
```

One bad record makes the backend refuse its whole batch, which the page drops without a word.

<a id="interface-report"></a>

**`report`** · `perf/bench/page.py:670-677` · function · ×0 files · ×0 uses

```python
def report(records: pl.DataFrame, started_at: datetime, instance: str) -> str
```

The browser report of *records* alone, read from a copy of them in a folder of their own.

<a id="interface-restore_settings"></a>

**`restore_settings`** · `perf/bench/page.py:631-634` · function · ×0 files · ×0 uses

```python
def restore_settings(backend: Backend, settings: Mapping[str, object]) -> None
```

Undo what using the page changed, as the last used model; null resets a setting that was not set before.

<a id="interface-run_desktop"></a>

**`run_desktop`** · `perf/bench/page.py:310-362` · function · ×0 files · ×0 uses

```python
def run_desktop(page: Page, sample: Sample) -> None
```

<a id="interface-run_phone"></a>

**`run_phone`** · `perf/bench/page.py:376-419` · function · ×0 files · ×0 uses

```python
def run_phone(page: Page, sample: Sample) -> None
```

<a id="interface-run_rounds"></a>

**`run_rounds`** · `perf/bench/page.py:295-307` · function · ×0 files · ×0 uses

```python
def run_rounds(page_url: str, sample: Sample, round_count: int) -> list[str]
```

Go through every interaction *round_count* times on desktop and phone; what failed, a line each.

<a id="interface-sample_content"></a>

**`sample_content`** · `perf/bench/page.py:480-518` · function · ×0 files · ×0 uses

```python
def sample_content(backend: Backend, plans_repo: Path) -> Iterator[Sample]
```

Make what the run opens and writes into, and take all of it away again.

<a id="interface-send_prompt"></a>

**`send_prompt`** · `perf/bench/page.py:453-459` · function · ×0 files · ×0 uses

```python
def send_prompt(page: Page) -> None
```

Send `PROMPT` and wait until the answer ended.

<a id="interface-session_entries"></a>

**`session_entries`** · `perf/bench/page.py:566-579` · function · ×0 files · ×0 uses

```python
def session_entries(parent_id: str, turn_count: int) -> Iterator[JsonObject]
```

The messages of *turn_count* turns, each after the one before, as `packages/harness-bridge/src/pi/sessionFile.ts` reads them.

<a id="interface-show_in_sidebar"></a>

**`show_in_sidebar`** · `perf/bench/page.py:462-468` · function · ×0 files · ×0 uses

```python
def show_in_sidebar(page: Page, project: str) -> None
```

Open the sidebar and the files of *project* in it, where a round before did not leave them open.

<a id="interface-sidebar_name"></a>

**`sidebar_name`** · `perf/bench/page.py:619-621` · function · ×0 files · ×0 uses

```python
def sidebar_name(backend: Backend, repo: Path) -> str
```

<a id="interface-text_block"></a>

**`text_block`** · `perf/bench/page.py:602-603` · function · ×0 files · ×0 uses

```python
def text_block(text: str) -> JsonObject
```

<a id="interface-turn_messages"></a>

**`turn_messages`** · `perf/bench/page.py:582-592` · function · ×0 files · ×0 uses

```python
def turn_messages(number: int) -> Iterator[JsonObject]
```

A question, `TOOL_CALLS_PER_TURN` tool calls with their output, and the answer.

<a id="interface-unmount"></a>

**`unmount`** · `perf/bench/page.py:542-543` · function · ×0 files · ×0 uses

```python
def unmount(backend: Backend, folder: Path) -> None
```

<a id="interface-use_picker"></a>

**`use_picker`** · `perf/bench/page.py:427-437` · function · ×0 files · ×0 uses

```python
def use_picker(page: Page, key: str, *, search: str = "", has_preview: bool = True) -> None
```

Open a picker, wait for its preview, search in it and close it.

<a id="interface-wait_for_records"></a>

**`wait_for_records`** · `perf/bench/page.py:651-659` · function · ×0 files · ×0 uses

```python
def wait_for_records(source: str) -> None
```

Wait until the measured backend stored what the pages sent last.
