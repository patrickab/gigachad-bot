# `perf/bench/page.py`

Benchmark that drives the web app in a headless browser and measures what users wait for, typing included.

Its run through the app clicks and types on desktop and phone size and then reports the page's own performance records per device. Its typing part, run on static builds of the frontend, times each key press in a long session, idle and while a scripted answer streams, and compares the builds. Its browser tab and setup helpers also serve the canvas benchmark.

Consumes:
- The `agent-browser` command, a running local backend and, for the run through the page, a task card on the main checkout's factory board
- The frontend's labels, data attributes and keyboard shortcuts
- Pi's session file format, to write a long session by hand
- The shared static-build tools, which serve a build, inject frames into its WebSocket and read browser traces
- The shape of the thread socket's event frames, to script a streaming answer

Provides:
- A browser report per device and the cost of recording itself, limit 1 ms per interaction
- Typing figures per build (wait per key press, and for a burst until the whole text shows), printed and recorded as `bench.page`, optionally with a slowed CPU or bunched answer updates
- A headless browser tab driven by real mouse and key events, with a chosen viewport and pixel ratio and its DevTools address, which the canvas benchmark builds on
- Mounting a folder, showing a project in the sidebar and restoring settings, shared with the canvas benchmark

Invariants:
- The sample repository, project, chat and sessions are removed afterwards, also on failure, and changed settings are restored

Facts:
- Typing is measured only with `--build` or `--only typing`; the run through the page is skipped only with `--only typing`
- The run through the page fails when an expected record is missing, a round stops or the backend refused a batch of records
- A change of UI labels or shortcuts breaks steps; a new interaction has to be added to the expected step lists
- Each round sends three prompts to a real model, two on desktop and one on the phone; typing asks no model
- A preview needs `--page` and `--plans-repo`, unless only typing is measured
- A `--plans-repo` other than the main checkout is mounted for the run below the board's repository: a preview's copy has the same name, and the run takes the last sidebar row of that name; one mounted before is mounted again afterwards
- The sample repository's `.agents/place.md` turns worktrees off: else the first message asks how to set the repository up and `send` counts until the answer
- Neovim draws a file as a picture and keeps every key while focused: the run waits for its focus instead of the text and blurs it before opening a new tab
- Another agent's browser on the same instance counts as part of the run
- Clicks wait until the target rests and is on top, so a sliding menu does not put another row under the pointer
- A build whose scripts contain `item.appended` is sent only the answer's new text, any other the whole answer each time
- The typing part fails when the page does not show the growing answer or the answer ends before the typing, so a build ignoring the frames does not pass for fast

## Directory

- [`perf/bench/`](../bench.md)

## Imports

- [`perf/bench/common.py`](common.py.md)
- [`perf/bench/open_session.py`](open_session.py.md)
- [`perf/bench/static_builds.py`](static_builds.py.md)
- [`perf/browser_report.py`](../browser_report.py.md)
- [`perf/recorder.py`](../recorder.py.md)
- [`perf/report_parts.py`](../report_parts.py.md)
- [`perf/store.py`](../store.py.md)

## Imported by

- [`perf/bench/canvas.py`](canvas.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DESKTOP_SIZE`](#interface-DESKTOP_SIZE) | constant | ×1 | ×1 |  | `perf/bench/page.py:94` |
| [`PHONE_SIZE`](#interface-PHONE_SIZE) | constant | ×1 | ×1 |  | `perf/bench/page.py:95` |
| [`Page`](#interface-Page) | class | ×1 | ×3 | One browser tab, driven by real mouse and key events. | `perf/bench/page.py:264-351` |
| [`mount`](#interface-mount) | function | ×1 | ×1 |  | `perf/bench/page.py:934-936` |
| [`restore_settings`](#interface-restore_settings) | function | ×1 | ×1 | Undo what using the page changed, as the last used model; null resets a setting that was not set before. | `perf/bench/page.py:1029-1032` |
| [`show_in_sidebar`](#interface-show_in_sidebar) | function | ×1 | ×1 | Open the sidebar and the files of *project* in it, where a round before did not leave them open. | `perf/bench/page.py:600-606` |
| [`ANSWER_CHARACTERS_PER_UPDATE`](#interface-ANSWER_CHARACTERS_PER_UPDATE) | constant | ×0 | ×0 |  | `perf/bench/page.py:199` |
| [`ANSWER_LENGTH`](#interface-ANSWER_LENGTH) | constant | ×0 | ×0 |  | `perf/bench/page.py:201` |
| [`ANSWER_TIMEOUT_SECONDS`](#interface-ANSWER_TIMEOUT_SECONDS) | constant | ×0 | ×0 |  | `perf/bench/page.py:97` |
| [`ANSWER_UPDATE_SECONDS`](#interface-ANSWER_UPDATE_SECONDS) | constant | ×0 | ×0 |  | `perf/bench/page.py:198` |
| [`APPENDED_EVENT`](#interface-APPENDED_EVENT) | constant | ×0 | ×0 |  | `perf/bench/page.py:202` |
| [`CENTER_AT_REST`](#interface-CENTER_AT_REST) | constant | ×0 | ×0 |  | `perf/bench/page.py:122-137` |
| [`CHANGED_FILE_COUNT`](#interface-CHANGED_FILE_COUNT) | constant | ×0 | ×0 |  | `perf/bench/page.py:111` |
| [`CHAT_PAIRS`](#interface-CHAT_PAIRS) | constant | ×0 | ×0 |  | `perf/bench/page.py:109` |
| [`COMPOSER`](#interface-COMPOSER) | constant | ×0 | ×0 |  | `perf/bench/page.py:195` |
| [`DESKTOP_STEPS`](#interface-DESKTOP_STEPS) | constant | ×0 | ×0 |  | `perf/bench/page.py:140-159` |
| [`DEVICES`](#interface-DEVICES) | constant | ×0 | ×0 |  | `perf/bench/page.py:92` |
| [`DEVICE_COLUMN`](#interface-DEVICE_COLUMN) | constant | ×0 | ×0 |  | `perf/bench/page.py:93` |
| [`EXPECTED_RECORDS`](#interface-EXPECTED_RECORDS) | constant | ×0 | ×0 |  | `perf/bench/page.py:237-247` |
| [`ExpectedRecord`](#interface-ExpectedRecord) | class | ×0 | ×0 | A record that must arrive; `name` None: any of the area. | `perf/bench/page.py:225-233` |
| [`FILE_COUNT`](#interface-FILE_COUNT) | constant | ×0 | ×0 |  | `perf/bench/page.py:110` |
| [`FIRST_QUESTION`](#interface-FIRST_QUESTION) | constant | ×0 | ×0 |  | `perf/bench/page.py:114` |
| [`LAST_CHAT_QUESTION`](#interface-LAST_CHAT_QUESTION) | constant | ×0 | ×0 |  | `perf/bench/page.py:116` |
| [`LAST_QUESTION`](#interface-LAST_QUESTION) | constant | ×0 | ×0 |  | `perf/bench/page.py:115` |
| [`LAST_TYPING_SESSION_QUESTION`](#interface-LAST_TYPING_SESSION_QUESTION) | constant | ×0 | ×0 |  | `perf/bench/page.py:194` |
| [`LONG_SESSION_TURNS`](#interface-LONG_SESSION_TURNS) | constant | ×0 | ×0 |  | `perf/bench/page.py:106` |
| [`MARK_TYPED_TEXT`](#interface-MARK_TYPED_TEXT) | constant | ×0 | ×0 |  | `perf/bench/page.py:179-192` |
| [`MOUNTS_PATH`](#interface-MOUNTS_PATH) | constant | ×0 | ×0 |  | `perf/bench/page.py:91` |
| [`NEOVIM_IN_FOCUS`](#interface-NEOVIM_IN_FOCUS) | constant | ×0 | ×0 |  | `perf/bench/page.py:365` |
| [`OPENED_FILE`](#interface-OPENED_FILE) | constant | ×0 | ×0 |  | `perf/bench/page.py:112` |
| [`PHONE_STEPS`](#interface-PHONE_STEPS) | constant | ×0 | ×0 |  | `perf/bench/page.py:160-173` |
| [`PICKER_PREVIEW`](#interface-PICKER_PREVIEW) | constant | ×0 | ×0 |  | `perf/bench/page.py:117-120` |
| [`PROMPT`](#interface-PROMPT) | constant | ×0 | ×0 |  | `perf/bench/page.py:138` |
| [`PageError`](#interface-PageError) | class | ×0 | ×0 | The page did not do what a step of the run waited for. | `perf/bench/page.py:221-222` |
| [`RECORDING_LIMIT_MS`](#interface-RECORDING_LIMIT_MS) | constant | ×0 | ×0 |  | `perf/bench/page.py:103` |
| [`RECORDS_QUIET_SECONDS`](#interface-RECORDS_QUIET_SECONDS) | constant | ×0 | ×0 |  | `perf/bench/page.py:100` |
| [`RECORDS_TIMEOUT_SECONDS`](#interface-RECORDS_TIMEOUT_SECONDS) | constant | ×0 | ×0 |  | `perf/bench/page.py:98` |
| [`SCROLL_STEPS`](#interface-SCROLL_STEPS) | constant | ×0 | ×0 |  | `perf/bench/page.py:101` |
| [`SCROLL_STEP_PX`](#interface-SCROLL_STEP_PX) | constant | ×0 | ×0 |  | `perf/bench/page.py:102` |
| [`SEARCHED_WORD`](#interface-SEARCHED_WORD) | constant | ×0 | ×0 |  | `perf/bench/page.py:113` |
| [`STEP_TIMEOUT_SECONDS`](#interface-STEP_TIMEOUT_SECONDS) | constant | ×0 | ×0 |  | `perf/bench/page.py:96` |
| [`Sample`](#interface-Sample) | class | ×0 | ×0 | What the run made for itself in the measured instance. | `perf/bench/page.py:251-261` |
| [`THREAD_SOCKET_PATH`](#interface-THREAD_SOCKET_PATH) | constant | ×0 | ×0 |  | `perf/bench/page.py:196` |
| [`TOOL_CALLS_PER_TURN`](#interface-TOOL_CALLS_PER_TURN) | constant | ×0 | ×0 |  | `perf/bench/page.py:107` |
| [`TOOL_OUTPUT_LINES`](#interface-TOOL_OUTPUT_LINES) | constant | ×0 | ×0 |  | `perf/bench/page.py:108` |
| [`TYPED_MARK`](#interface-TYPED_MARK) | constant | ×0 | ×0 |  | `perf/bench/page.py:177` |
| [`TYPED_SENTENCE`](#interface-TYPED_SENTENCE) | constant | ×0 | ×0 |  | `perf/bench/page.py:176` |
| [`TYPING_SESSION_TURNS`](#interface-TYPING_SESSION_TURNS) | constant | ×0 | ×0 |  | `perf/bench/page.py:193` |
| [`Typed`](#interface-Typed) | class | ×0 | ×0 | What typing one text once was like for the user. | `perf/bench/page.py:609-617` |
| [`TypingConditions`](#interface-TypingConditions) | class | ×0 | ×0 | What makes the page slower than it is on this machine. | `perf/bench/page.py:620-630` |
| [`TypingDesk`](#interface-TypingDesk) | class | ×0 | ×0 | The browser tab that types, and the session it types in. | `perf/bench/page.py:634-641` |
| [`WAYS_OF_TYPING`](#interface-WAYS_OF_TYPING) | constant | ×0 | ×0 |  | `perf/bench/page.py:215-218` |
| [`WayOfTyping`](#interface-WayOfTyping) | class | ×0 | ×0 |  | `perf/bench/page.py:207-212` |
| [`answer_frames`](#interface-answer_frames) | function | ×0 | ×0 | The socket's frames of a scripted turn: those that open it, and those that come at the pace of a growing answer. | `perf/bench/page.py:763-786` |
| [`answer_text`](#interface-answer_text) | function | ×0 | ×0 |  | `perf/bench/page.py:1004-1008` |
| [`assistant_message`](#interface-assistant_message) | function | ×0 | ×0 |  | `perf/bench/page.py:993-997` |
| [`create_chat`](#interface-create_chat) | function | ×0 | ×0 |  | `perf/bench/page.py:943-949` |
| [`create_repository`](#interface-create_repository) | function | ×0 | ×0 | Make a git repository of `FILE_COUNT` files, of which `CHANGED_FILE_COUNT` have uncommitted changes. | `perf/bench/page.py:914-931` |
| [`create_session`](#interface-create_session) | function | ×0 | ×0 | Start a session and write *turn_count* finished turns into its file; its thread id. | `perf/bench/page.py:952-961` |
| [`delete_sessions`](#interface-delete_sessions) | function | ×0 | ×0 | Delete the sessions the run and its pages started: *name* is in their title or in their folder. | `perf/bench/page.py:1022-1026` |
| [`document_heading`](#interface-document_heading) | function | ×0 | ×0 |  | `perf/bench/page.py:865-866` |
| [`document_name`](#interface-document_name) | function | ×0 | ×0 |  | `perf/bench/page.py:861-862` |
| [`knows_appended_text`](#interface-knows_appended_text) | function | ×0 | ×0 |  | `perf/bench/page.py:678-679` |
| [`link_to`](#interface-link_to) | function | ×0 | ×0 | The path that opens the app with *item* in a tab. | `perf/bench/page.py:492-494` |
| [`main`](#interface-main) | function | ×0 | ×0 |  | `perf/bench/page.py:368-397` |
| [`measure_page`](#interface-measure_page) | function | ×0 | ×0 | Go through the page and report what it recorded; exits naming what failed or did not arrive. | `perf/bench/page.py:400-419` |
| [`measure_typing`](#interface-measure_typing) | function | ×0 | ×0 | Measure, print and record typing in each of *builds*. | `perf/bench/page.py:644-675` |
| [`missing_records`](#interface-missing_records) | function | ×0 | ×0 |  | `perf/bench/page.py:1099-1102` |
| [`open_new_tab`](#interface-open_new_tab) | function | ×0 | ×0 |  | `perf/bench/page.py:558-562` |
| [`open_phone_board`](#interface-open_phone_board) | function | ×0 | ×0 |  | `perf/bench/page.py:585-588` |
| [`open_plans`](#interface-open_plans) | function | ×0 | ×0 | Open all plans of *project* from its row in the sidebar, then their graph, and close both for the next round. | `perf/bench/page.py:497-509` |
| [`part_heading_before`](#interface-part_heading_before) | function | ×0 | ×0 | The heading of the last section that is complete in the first *length* characters of the answer. | `perf/bench/page.py:795-798` |
| [`pi_sessions_folder`](#interface-pi_sessions_folder) | function | ×0 | ×0 | Where the engine of *backend* keeps its session files: a preview runs one of its own. | `perf/bench/page.py:1011-1014` |
| [`pick`](#interface-pick) | function | ×0 | ×0 |  | `perf/bench/page.py:578-582` |
| [`print_typing`](#interface-print_typing) | function | ×0 | ×0 | One line per case and build, its percentiles over the keys of all runs, the other figures the median of the runs. | `perf/bench/page.py:842-858` |
| [`raw_line`](#interface-raw_line) | function | ×0 | ×0 | The raw record line of one stored row. | `perf/bench/page.py:1091-1096` |
| [`record_typing`](#interface-record_typing) | function | ×0 | ×0 |  | `perf/bench/page.py:831-839` |
| [`recording_cost`](#interface-recording_cost) | function | ×0 | ×0 | What the recording itself took of the page's main thread, against its limit. | `perf/bench/page.py:1111-1123` |
| [`recording_source`](#interface-recording_source) | function | ×0 | ×0 | The name of the raw record file `backend` writes. | `perf/bench/page.py:1035-1046` |
| [`records_of_run`](#interface-records_of_run) | function | ×0 | ×0 | The records of the run's pages and, for the split of a wait, those of every process under their traces. | `perf/bench/page.py:1060-1065` |
| [`records_read_from`](#interface-records_read_from) | function | ×0 | ×0 |  | `perf/bench/page.py:1079-1088` |
| [`refused_batches`](#interface-refused_batches) | function | ×0 | ×0 |  | `perf/bench/page.py:1105-1108` |
| [`report`](#interface-report) | function | ×0 | ×0 | The browser report of `records` alone. | `perf/bench/page.py:1068-1075` |
| [`run_desktop`](#interface-run_desktop) | function | ×0 | ×0 |  | `perf/bench/page.py:437-489` |
| [`run_phone`](#interface-run_phone) | function | ×0 | ×0 |  | `perf/bench/page.py:512-555` |
| [`run_rounds`](#interface-run_rounds) | function | ×0 | ×0 | Go through every interaction *round_count* times on desktop and phone; what failed, a line each. | `perf/bench/page.py:422-434` |
| [`sample_content`](#interface-sample_content) | function | ×0 | ×0 | Make what the run opens and writes into, and take all of it away again. | `perf/bench/page.py:870-911` |
| [`scripted_answer`](#interface-scripted_answer) | function | ×0 | ×0 | About `ANSWER_LENGTH` characters of markdown, in sections of a paragraph, a list, a table, a formula and code each. | `perf/bench/page.py:789-792` |
| [`scripted_section`](#interface-scripted_section) | function | ×0 | ×0 |  | `perf/bench/page.py:801-814` |
| [`send_prompt`](#interface-send_prompt) | function | ×0 | ×0 | Send `PROMPT` and wait until the answer ended. | `perf/bench/page.py:591-597` |
| [`session_entries`](#interface-session_entries) | function | ×0 | ×0 | The session file entries of `turn_count` turns, chained after `parent_id`. | `perf/bench/page.py:964-977` |
| [`sidebar_name`](#interface-sidebar_name) | function | ×0 | ×0 |  | `perf/bench/page.py:1017-1019` |
| [`text_block`](#interface-text_block) | function | ×0 | ×0 |  | `perf/bench/page.py:1000-1001` |
| [`turn_messages`](#interface-turn_messages) | function | ×0 | ×0 | A question, `TOOL_CALLS_PER_TURN` tool calls with their output, and the answer. | `perf/bench/page.py:980-990` |
| [`type_in_session`](#interface-type_in_session) | function | ×0 | ×0 | Type in each way into the newly opened session, first idle and then while the answer streams. | `perf/bench/page.py:696-729` |
| [`type_text`](#interface-type_text) | function | ×0 | ×0 | Type into the empty composer, and empty it again. | `perf/bench/page.py:732-747` |
| [`typed_in`](#interface-typed_in) | function | ×0 | ×0 | Match each key press with the first picture of a text that holds its character. | `perf/bench/page.py:750-760` |
| [`typing_figures`](#interface-typing_figures) | function | ×0 | ×0 |  | `perf/bench/page.py:817-822` |
| [`typing_line`](#interface-typing_line) | function | ×0 | ×0 |  | `perf/bench/page.py:825-828` |
| [`typing_session`](#interface-typing_session) | function | ×0 | ×0 | Make the session to type in, by its thread id and its link, and remove it again. | `perf/bench/page.py:683-693` |
| [`unmount`](#interface-unmount) | function | ×0 | ×0 |  | `perf/bench/page.py:939-940` |
| [`use_picker`](#interface-use_picker) | function | ×0 | ×0 | Open a picker, wait for its preview, search in it and close it. | `perf/bench/page.py:565-575` |
| [`wait_for_records`](#interface-wait_for_records) | function | ×0 | ×0 | Wait until the measured backend stored what the pages sent last. | `perf/bench/page.py:1049-1057` |

<a id="interface-DESKTOP_SIZE"></a>

**`DESKTOP_SIZE`** · `perf/bench/page.py:94` · constant · ×1 files · ×1 uses

```python
DESKTOP_SIZE
```

<a id="interface-PHONE_SIZE"></a>

**`PHONE_SIZE`** · `perf/bench/page.py:95` · constant · ×1 files · ×1 uses

```python
PHONE_SIZE
```

<a id="interface-Page"></a>

**`Page`** · `perf/bench/page.py:264-351` · class · ×1 files · ×3 uses

```python
class Page
```

One browser tab, driven by real mouse and key events.

<a id="interface-mount"></a>

**`mount`** · `perf/bench/page.py:934-936` · function · ×1 files · ×1 uses

```python
def mount(backend: Backend, folder: Path, cleanup: ExitStack) -> None
```

<a id="interface-restore_settings"></a>

**`restore_settings`** · `perf/bench/page.py:1029-1032` · function · ×1 files · ×1 uses

```python
def restore_settings(backend: Backend, settings: Mapping[str, object]) -> None
```

Undo what using the page changed, as the last used model; null resets a setting that was not set before.

<a id="interface-show_in_sidebar"></a>

**`show_in_sidebar`** · `perf/bench/page.py:600-606` · function · ×1 files · ×1 uses

```python
def show_in_sidebar(page: Page, project: str) -> None
```

Open the sidebar and the files of *project* in it, where a round before did not leave them open.

<a id="interface-ANSWER_CHARACTERS_PER_UPDATE"></a>

**`ANSWER_CHARACTERS_PER_UPDATE`** · `perf/bench/page.py:199` · constant · ×0 files · ×0 uses

```python
ANSWER_CHARACTERS_PER_UPDATE
```

<a id="interface-ANSWER_LENGTH"></a>

**`ANSWER_LENGTH`** · `perf/bench/page.py:201` · constant · ×0 files · ×0 uses

```python
ANSWER_LENGTH
```

<a id="interface-ANSWER_TIMEOUT_SECONDS"></a>

**`ANSWER_TIMEOUT_SECONDS`** · `perf/bench/page.py:97` · constant · ×0 files · ×0 uses

```python
ANSWER_TIMEOUT_SECONDS
```

<a id="interface-ANSWER_UPDATE_SECONDS"></a>

**`ANSWER_UPDATE_SECONDS`** · `perf/bench/page.py:198` · constant · ×0 files · ×0 uses

```python
ANSWER_UPDATE_SECONDS
```

<a id="interface-APPENDED_EVENT"></a>

**`APPENDED_EVENT`** · `perf/bench/page.py:202` · constant · ×0 files · ×0 uses

```python
APPENDED_EVENT
```

<a id="interface-CENTER_AT_REST"></a>

**`CENTER_AT_REST`** · `perf/bench/page.py:122-137` · constant · ×0 files · ×0 uses

```python
CENTER_AT_REST
```

<a id="interface-CHANGED_FILE_COUNT"></a>

**`CHANGED_FILE_COUNT`** · `perf/bench/page.py:111` · constant · ×0 files · ×0 uses

```python
CHANGED_FILE_COUNT
```

<a id="interface-CHAT_PAIRS"></a>

**`CHAT_PAIRS`** · `perf/bench/page.py:109` · constant · ×0 files · ×0 uses

```python
CHAT_PAIRS
```

<a id="interface-COMPOSER"></a>

**`COMPOSER`** · `perf/bench/page.py:195` · constant · ×0 files · ×0 uses

```python
COMPOSER
```

<a id="interface-DESKTOP_STEPS"></a>

**`DESKTOP_STEPS`** · `perf/bench/page.py:140-159` · constant · ×0 files · ×0 uses

```python
DESKTOP_STEPS
```

<a id="interface-DEVICES"></a>

**`DEVICES`** · `perf/bench/page.py:92` · constant · ×0 files · ×0 uses

```python
DEVICES
```

<a id="interface-DEVICE_COLUMN"></a>

**`DEVICE_COLUMN`** · `perf/bench/page.py:93` · constant · ×0 files · ×0 uses

```python
DEVICE_COLUMN
```

<a id="interface-EXPECTED_RECORDS"></a>

**`EXPECTED_RECORDS`** · `perf/bench/page.py:237-247` · constant · ×0 files · ×0 uses

```python
EXPECTED_RECORDS
```

<a id="interface-ExpectedRecord"></a>

**`ExpectedRecord`** · `perf/bench/page.py:225-233` · class · ×0 files · ×0 uses

```python
class ExpectedRecord(NamedTuple)
```

A record that must arrive; `name` None: any of the area.

<a id="interface-FILE_COUNT"></a>

**`FILE_COUNT`** · `perf/bench/page.py:110` · constant · ×0 files · ×0 uses

```python
FILE_COUNT
```

<a id="interface-FIRST_QUESTION"></a>

**`FIRST_QUESTION`** · `perf/bench/page.py:114` · constant · ×0 files · ×0 uses

```python
FIRST_QUESTION
```

<a id="interface-LAST_CHAT_QUESTION"></a>

**`LAST_CHAT_QUESTION`** · `perf/bench/page.py:116` · constant · ×0 files · ×0 uses

```python
LAST_CHAT_QUESTION
```

<a id="interface-LAST_QUESTION"></a>

**`LAST_QUESTION`** · `perf/bench/page.py:115` · constant · ×0 files · ×0 uses

```python
LAST_QUESTION
```

<a id="interface-LAST_TYPING_SESSION_QUESTION"></a>

**`LAST_TYPING_SESSION_QUESTION`** · `perf/bench/page.py:194` · constant · ×0 files · ×0 uses

```python
LAST_TYPING_SESSION_QUESTION
```

<a id="interface-LONG_SESSION_TURNS"></a>

**`LONG_SESSION_TURNS`** · `perf/bench/page.py:106` · constant · ×0 files · ×0 uses

```python
LONG_SESSION_TURNS
```

<a id="interface-MARK_TYPED_TEXT"></a>

**`MARK_TYPED_TEXT`** · `perf/bench/page.py:179-192` · constant · ×0 files · ×0 uses

```python
MARK_TYPED_TEXT
```

<a id="interface-MOUNTS_PATH"></a>

**`MOUNTS_PATH`** · `perf/bench/page.py:91` · constant · ×0 files · ×0 uses

```python
MOUNTS_PATH
```

<a id="interface-NEOVIM_IN_FOCUS"></a>

**`NEOVIM_IN_FOCUS`** · `perf/bench/page.py:365` · constant · ×0 files · ×0 uses

```python
NEOVIM_IN_FOCUS
```

<a id="interface-OPENED_FILE"></a>

**`OPENED_FILE`** · `perf/bench/page.py:112` · constant · ×0 files · ×0 uses

```python
OPENED_FILE
```

<a id="interface-PHONE_STEPS"></a>

**`PHONE_STEPS`** · `perf/bench/page.py:160-173` · constant · ×0 files · ×0 uses

```python
PHONE_STEPS
```

<a id="interface-PICKER_PREVIEW"></a>

**`PICKER_PREVIEW`** · `perf/bench/page.py:117-120` · constant · ×0 files · ×0 uses

```python
PICKER_PREVIEW
```

<a id="interface-PROMPT"></a>

**`PROMPT`** · `perf/bench/page.py:138` · constant · ×0 files · ×0 uses

```python
PROMPT
```

<a id="interface-PageError"></a>

**`PageError`** · `perf/bench/page.py:221-222` · class · ×0 files · ×0 uses

```python
class PageError(RuntimeError)
```

The page did not do what a step of the run waited for.

<a id="interface-RECORDING_LIMIT_MS"></a>

**`RECORDING_LIMIT_MS`** · `perf/bench/page.py:103` · constant · ×0 files · ×0 uses

```python
RECORDING_LIMIT_MS
```

<a id="interface-RECORDS_QUIET_SECONDS"></a>

**`RECORDS_QUIET_SECONDS`** · `perf/bench/page.py:100` · constant · ×0 files · ×0 uses

```python
RECORDS_QUIET_SECONDS
```

<a id="interface-RECORDS_TIMEOUT_SECONDS"></a>

**`RECORDS_TIMEOUT_SECONDS`** · `perf/bench/page.py:98` · constant · ×0 files · ×0 uses

```python
RECORDS_TIMEOUT_SECONDS
```

<a id="interface-SCROLL_STEPS"></a>

**`SCROLL_STEPS`** · `perf/bench/page.py:101` · constant · ×0 files · ×0 uses

```python
SCROLL_STEPS
```

<a id="interface-SCROLL_STEP_PX"></a>

**`SCROLL_STEP_PX`** · `perf/bench/page.py:102` · constant · ×0 files · ×0 uses

```python
SCROLL_STEP_PX
```

<a id="interface-SEARCHED_WORD"></a>

**`SEARCHED_WORD`** · `perf/bench/page.py:113` · constant · ×0 files · ×0 uses

```python
SEARCHED_WORD
```

<a id="interface-STEP_TIMEOUT_SECONDS"></a>

**`STEP_TIMEOUT_SECONDS`** · `perf/bench/page.py:96` · constant · ×0 files · ×0 uses

```python
STEP_TIMEOUT_SECONDS
```

<a id="interface-Sample"></a>

**`Sample`** · `perf/bench/page.py:251-261` · class · ×0 files · ×0 uses

```python
class Sample
```

What the run made for itself in the measured instance.

<a id="interface-THREAD_SOCKET_PATH"></a>

**`THREAD_SOCKET_PATH`** · `perf/bench/page.py:196` · constant · ×0 files · ×0 uses

```python
THREAD_SOCKET_PATH
```

<a id="interface-TOOL_CALLS_PER_TURN"></a>

**`TOOL_CALLS_PER_TURN`** · `perf/bench/page.py:107` · constant · ×0 files · ×0 uses

```python
TOOL_CALLS_PER_TURN
```

<a id="interface-TOOL_OUTPUT_LINES"></a>

**`TOOL_OUTPUT_LINES`** · `perf/bench/page.py:108` · constant · ×0 files · ×0 uses

```python
TOOL_OUTPUT_LINES
```

<a id="interface-TYPED_MARK"></a>

**`TYPED_MARK`** · `perf/bench/page.py:177` · constant · ×0 files · ×0 uses

```python
TYPED_MARK
```

<a id="interface-TYPED_SENTENCE"></a>

**`TYPED_SENTENCE`** · `perf/bench/page.py:176` · constant · ×0 files · ×0 uses

```python
TYPED_SENTENCE
```

<a id="interface-TYPING_SESSION_TURNS"></a>

**`TYPING_SESSION_TURNS`** · `perf/bench/page.py:193` · constant · ×0 files · ×0 uses

```python
TYPING_SESSION_TURNS
```

<a id="interface-Typed"></a>

**`Typed`** · `perf/bench/page.py:609-617` · class · ×0 files · ×0 uses

```python
class Typed(NamedTuple)
```

What typing one text once was like for the user.

<a id="interface-TypingConditions"></a>

**`TypingConditions`** · `perf/bench/page.py:620-630` · class · ×0 files · ×0 uses

```python
class TypingConditions(NamedTuple)
```

What makes the page slower than it is on this machine.

<a id="interface-TypingDesk"></a>

**`TypingDesk`** · `perf/bench/page.py:634-641` · class · ×0 files · ×0 uses

```python
class TypingDesk
```

The browser tab that types, and the session it types in.

<a id="interface-WAYS_OF_TYPING"></a>

**`WAYS_OF_TYPING`** · `perf/bench/page.py:215-218` · constant · ×0 files · ×0 uses

```python
WAYS_OF_TYPING
```

<a id="interface-WayOfTyping"></a>

**`WayOfTyping`** · `perf/bench/page.py:207-212` · class · ×0 files · ×0 uses

```python
class WayOfTyping(NamedTuple)
```

<a id="interface-answer_frames"></a>

**`answer_frames`** · `perf/bench/page.py:763-786` · function · ×0 files · ×0 uses

```python
def answer_frames(thread_id: str, answer_form: str) -> tuple[list[str], list[str]]
```

The socket's frames of a scripted turn: those that open it, and those that come at the pace of a growing answer.

<a id="interface-answer_text"></a>

**`answer_text`** · `perf/bench/page.py:1004-1008` · function · ×0 files · ×0 uses

```python
def answer_text(number: int) -> str
```

<a id="interface-assistant_message"></a>

**`assistant_message`** · `perf/bench/page.py:993-997` · function · ×0 files · ×0 uses

```python
def assistant_message(block: JsonObject, stop_reason: str) -> JsonObject
```

<a id="interface-create_chat"></a>

**`create_chat`** · `perf/bench/page.py:943-949` · function · ×0 files · ×0 uses

```python
def create_chat(backend: Backend, name: str, title: str, cleanup: ExitStack) -> None
```

<a id="interface-create_repository"></a>

**`create_repository`** · `perf/bench/page.py:914-931` · function · ×0 files · ×0 uses

```python
def create_repository(folder: Path, cleanup: ExitStack) -> None
```

Make a git repository of `FILE_COUNT` files, of which `CHANGED_FILE_COUNT` have uncommitted changes.

<a id="interface-create_session"></a>

**`create_session`** · `perf/bench/page.py:952-961` · function · ×0 files · ×0 uses

```python
def create_session(backend: Backend, sessions_folder: Path, folder: Path, title: str, *, turn_count: int) -> str
```

Start a session and write *turn_count* finished turns into its file; its thread id.

<a id="interface-delete_sessions"></a>

**`delete_sessions`** · `perf/bench/page.py:1022-1026` · function · ×0 files · ×0 uses

```python
def delete_sessions(backend: Backend, name: str) -> None
```

Delete the sessions the run and its pages started: *name* is in their title or in their folder.

<a id="interface-document_heading"></a>

**`document_heading`** · `perf/bench/page.py:865-866` · function · ×0 files · ×0 uses

```python
def document_heading(sample_name: str) -> str
```

<a id="interface-document_name"></a>

**`document_name`** · `perf/bench/page.py:861-862` · function · ×0 files · ×0 uses

```python
def document_name(sample_name: str) -> str
```

<a id="interface-knows_appended_text"></a>

**`knows_appended_text`** · `perf/bench/page.py:678-679` · function · ×0 files · ×0 uses

```python
def knows_appended_text(build: Build) -> bool
```

<a id="interface-link_to"></a>

**`link_to`** · `perf/bench/page.py:492-494` · function · ×0 files · ×0 uses

```python
def link_to(item: Mapping[str, str]) -> str
```

The path that opens the app with *item* in a tab.

<a id="interface-main"></a>

**`main`** · `perf/bench/page.py:368-397` · function · ×0 files · ×0 uses

```python
def main() -> None
```

<a id="interface-measure_page"></a>

**`measure_page`** · `perf/bench/page.py:400-419` · function · ×0 files · ×0 uses

```python
def measure_page(backend: Backend, arguments: argparse.Namespace) -> None
```

Go through the page and report what it recorded; exits naming what failed or did not arrive.

<a id="interface-measure_typing"></a>

**`measure_typing`** · `perf/bench/page.py:644-675` · function · ×0 files · ×0 uses

```python
def measure_typing(backend: Backend, builds: Sequence[Build], run_count: int, conditions: TypingConditions) -> None
```

Measure, print and record typing in each of *builds*.

<a id="interface-missing_records"></a>

**`missing_records`** · `perf/bench/page.py:1099-1102` · function · ×0 files · ×0 uses

```python
def missing_records(records: pl.DataFrame) -> list[str]
```

<a id="interface-open_new_tab"></a>

**`open_new_tab`** · `perf/bench/page.py:558-562` · function · ×0 files · ×0 uses

```python
def open_new_tab(page: Page) -> None
```

<a id="interface-open_phone_board"></a>

**`open_phone_board`** · `perf/bench/page.py:585-588` · function · ×0 files · ×0 uses

```python
def open_phone_board(page: Page) -> None
```

<a id="interface-open_plans"></a>

**`open_plans`** · `perf/bench/page.py:497-509` · function · ×0 files · ×0 uses

```python
def open_plans(page: Page, project: str) -> None
```

Open all plans of *project* from its row in the sidebar, then their graph, and close both for the next round.

<a id="interface-part_heading_before"></a>

**`part_heading_before`** · `perf/bench/page.py:795-798` · function · ×0 files · ×0 uses

```python
def part_heading_before(length: int) -> str
```

The heading of the last section that is complete in the first *length* characters of the answer.

<a id="interface-pi_sessions_folder"></a>

**`pi_sessions_folder`** · `perf/bench/page.py:1011-1014` · function · ×0 files · ×0 uses

```python
def pi_sessions_folder(backend: Backend) -> Path
```

Where the engine of *backend* keeps its session files: a preview runs one of its own.

<a id="interface-pick"></a>

**`pick`** · `perf/bench/page.py:578-582` · function · ×0 files · ×0 uses

```python
def pick(page: Page, key: str, title: str) -> None
```

<a id="interface-print_typing"></a>

**`print_typing`** · `perf/bench/page.py:842-858` · function · ×0 files · ×0 uses

```python
def print_typing(runs: Mapping[str, Mapping[str, Sequence[Typed]]], run_count: int) -> None
```

One line per case and build, its percentiles over the keys of all runs, the other figures the median of the runs.

<a id="interface-raw_line"></a>

**`raw_line`** · `perf/bench/page.py:1091-1096` · function · ×0 files · ×0 uses

```python
def raw_line(at: datetime, detail: str | None, **columns: object) -> str
```

The raw record line of one stored row.

<a id="interface-record_typing"></a>

**`record_typing`** · `perf/bench/page.py:831-839` · function · ×0 files · ×0 uses

```python
def record_typing(runs: Mapping[str, Sequence[Typed]], conditions: TypingConditions, detail: Mapping[str, str | bool]) -> None
```

<a id="interface-recording_cost"></a>

**`recording_cost`** · `perf/bench/page.py:1111-1123` · function · ×0 files · ×0 uses

```python
def recording_cost(records: pl.DataFrame) -> str
```

What the recording itself took of the page's main thread, against its limit.

<a id="interface-recording_source"></a>

**`recording_source`** · `perf/bench/page.py:1035-1046` · function · ×0 files · ×0 uses

```python
def recording_source(backend: Backend) -> str
```

The name of the raw record file `backend` writes.

<a id="interface-records_of_run"></a>

**`records_of_run`** · `perf/bench/page.py:1060-1065` · function · ×0 files · ×0 uses

```python
def records_of_run(source: str, started_at: datetime, instance: str) -> pl.DataFrame
```

The records of the run's pages and, for the split of a wait, those of every process under their traces.

<a id="interface-records_read_from"></a>

**`records_read_from`** · `perf/bench/page.py:1079-1088` · function · ×0 files · ×0 uses

```python
def records_read_from(folder: str) -> Iterator[None]
```

<a id="interface-refused_batches"></a>

**`refused_batches`** · `perf/bench/page.py:1105-1108` · function · ×0 files · ×0 uses

```python
def refused_batches(records: pl.DataFrame) -> list[str]
```

<a id="interface-report"></a>

**`report`** · `perf/bench/page.py:1068-1075` · function · ×0 files · ×0 uses

```python
def report(records: pl.DataFrame, started_at: datetime, instance: str) -> str
```

The browser report of `records` alone.

<a id="interface-run_desktop"></a>

**`run_desktop`** · `perf/bench/page.py:437-489` · function · ×0 files · ×0 uses

```python
def run_desktop(page: Page, sample: Sample) -> None
```

<a id="interface-run_phone"></a>

**`run_phone`** · `perf/bench/page.py:512-555` · function · ×0 files · ×0 uses

```python
def run_phone(page: Page, sample: Sample) -> None
```

<a id="interface-run_rounds"></a>

**`run_rounds`** · `perf/bench/page.py:422-434` · function · ×0 files · ×0 uses

```python
def run_rounds(page_url: str, sample: Sample, round_count: int) -> list[str]
```

Go through every interaction *round_count* times on desktop and phone; what failed, a line each.

<a id="interface-sample_content"></a>

**`sample_content`** · `perf/bench/page.py:870-911` · function · ×0 files · ×0 uses

```python
def sample_content(backend: Backend, plans_repo: Path) -> Iterator[Sample]
```

Make what the run opens and writes into, and take all of it away again.

<a id="interface-scripted_answer"></a>

**`scripted_answer`** · `perf/bench/page.py:789-792` · function · ×0 files · ×0 uses

```python
def scripted_answer() -> str
```

About `ANSWER_LENGTH` characters of markdown, in sections of a paragraph, a list, a table, a formula and code each.

<a id="interface-scripted_section"></a>

**`scripted_section`** · `perf/bench/page.py:801-814` · function · ×0 files · ×0 uses

```python
def scripted_section(number: int) -> str
```

<a id="interface-send_prompt"></a>

**`send_prompt`** · `perf/bench/page.py:591-597` · function · ×0 files · ×0 uses

```python
def send_prompt(page: Page) -> None
```

Send `PROMPT` and wait until the answer ended.

<a id="interface-session_entries"></a>

**`session_entries`** · `perf/bench/page.py:964-977` · function · ×0 files · ×0 uses

```python
def session_entries(parent_id: str, turn_count: int) -> Iterator[JsonObject]
```

The session file entries of `turn_count` turns, chained after `parent_id`.

<a id="interface-sidebar_name"></a>

**`sidebar_name`** · `perf/bench/page.py:1017-1019` · function · ×0 files · ×0 uses

```python
def sidebar_name(backend: Backend, repo: Path) -> str
```

<a id="interface-text_block"></a>

**`text_block`** · `perf/bench/page.py:1000-1001` · function · ×0 files · ×0 uses

```python
def text_block(text: str) -> JsonObject
```

<a id="interface-turn_messages"></a>

**`turn_messages`** · `perf/bench/page.py:980-990` · function · ×0 files · ×0 uses

```python
def turn_messages(number: int) -> Iterator[JsonObject]
```

A question, `TOOL_CALLS_PER_TURN` tool calls with their output, and the answer.

<a id="interface-type_in_session"></a>

**`type_in_session`** · `perf/bench/page.py:696-729` · function · ×0 files · ×0 uses

```python
def type_in_session(desk: TypingDesk, server: ServedBuild, answer_form: str) -> dict[str, Typed]
```

Type in each way into the newly opened session, first idle and then while the answer streams.

<a id="interface-type_text"></a>

**`type_text`** · `perf/bench/page.py:732-747` · function · ×0 files · ×0 uses

```python
def type_text(desk: TypingDesk, way: WayOfTyping) -> Typed
```

Type into the empty composer, and empty it again.

<a id="interface-typed_in"></a>

**`typed_in`** · `perf/bench/page.py:750-760` · function · ×0 files · ×0 uses

```python
def typed_in(trace: Trace, key_count: int, machine_load: float) -> Typed
```

Match each key press with the first picture of a text that holds its character.

<a id="interface-typing_figures"></a>

**`typing_figures`** · `perf/bench/page.py:817-822` · function · ×0 files · ×0 uses

```python
def typing_figures(case: str, typed: Typed) -> dict[str, float]
```

<a id="interface-typing_line"></a>

**`typing_line`** · `perf/bench/page.py:825-828` · function · ×0 files · ×0 uses

```python
def typing_line(case: str, label: str, typed: Typed) -> str
```

<a id="interface-typing_session"></a>

**`typing_session`** · `perf/bench/page.py:683-693` · function · ×0 files · ×0 uses

```python
def typing_session(backend: Backend) -> Iterator[tuple[str, str]]
```

Make the session to type in, by its thread id and its link, and remove it again.

<a id="interface-unmount"></a>

**`unmount`** · `perf/bench/page.py:939-940` · function · ×0 files · ×0 uses

```python
def unmount(backend: Backend, folder: Path) -> None
```

<a id="interface-use_picker"></a>

**`use_picker`** · `perf/bench/page.py:565-575` · function · ×0 files · ×0 uses

```python
def use_picker(page: Page, key: str, *, search: str = "", has_preview: bool = True) -> None
```

Open a picker, wait for its preview, search in it and close it.

<a id="interface-wait_for_records"></a>

**`wait_for_records`** · `perf/bench/page.py:1049-1057` · function · ×0 files · ×0 uses

```python
def wait_for_records(source: str) -> None
```

Wait until the measured backend stored what the pages sent last.
