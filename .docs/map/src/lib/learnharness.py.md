# `src/lib/learnharness.py`

Server-to-server client for LearnHarness, the learn mode's teaching surface.

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/upstream.py`](upstream.py.md)

## Imported by

- [`src/backend/learnharness_gate.py`](../backend/learnharness_gate.py.md)
- [`src/backend/routes/config.py`](../backend/routes/config.py.md)
- [`src/backend/routes/learn.py`](../backend/routes/learn.py.md)
- [`src/backend/routes/projects.py`](../backend/routes/projects.py.md)
- [`src/lib/tools.py`](tools.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ContractModel`](#interface-ContractModel) | class | ×0 | ×0 | LearnHarness JSON is camelCase, gigachad's API is snake_case: validate by alias, serialize by field name. | `src/lib/learnharness.py:45-48` |
| [`DEFAULT_URL`](#interface-DEFAULT_URL) | constant | ×0 | ×0 |  | `src/lib/learnharness.py:24` |
| [`DELETE_TIMEOUT_SECONDS`](#interface-DELETE_TIMEOUT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/learnharness.py:40` |
| [`DeleteMode`](#interface-DeleteMode) | constant | ×0 | ×0 |  | `src/lib/learnharness.py:71` |
| [`LearnSession`](#interface-LearnSession) | class | ×0 | ×0 | A learn session: LearnHarness's `ChatListItem`, reduced to what the shell shows (its sidebar row's state included). | `src/lib/learnharness.py:51-67` |
| [`NO_SUCH_SESSION`](#interface-NO_SUCH_SESSION) | constant | ×0 | ×0 |  | `src/lib/learnharness.py:42` |
| [`SessionExport`](#interface-SessionExport) | class | ×0 | ×0 | A session as LearnHarness exports it: one Markdown document and the file name it suggests. | `src/lib/learnharness.py:75-79` |
| [`TURN_START_TIMEOUT`](#interface-TURN_START_TIMEOUT) | constant | ×0 | ×0 |  | `src/lib/learnharness.py:38` |
| [`client`](#interface-client) | constant | ×0 | ×0 |  | `src/lib/learnharness.py:26` |
| [`create_session`](#interface-create_session) | function | ×0 | ×0 | A new, empty learn session. LearnHarness stamps it with its current strong model tier. | `src/lib/learnharness.py:105-107` |
| [`delete_session`](#interface-delete_session) | function | ×0 | ×0 | Delete a learn session and its jobs. An unknown session counts as deleted. | `src/lib/learnharness.py:130-145` |
| [`export_markdown`](#interface-export_markdown) | function | ×0 | ×0 | The whole session as one Markdown document (`GET /api/chats/&lt;id>/markdown`, the sidebar's "Export as Markdown"). | `src/lib/learnharness.py:152-162` |
| [`learnharness_frame_url`](#interface-learnharness_frame_url) | function | ×0 | ×0 | Base URL the browser frames LearnHarness from, `GIGACHAD_LEARNHARNESS_FRAME_URL` when it sits behind the Tailnet gate. | `src/lib/learnharness.py:29-31` |
| [`list_sessions`](#interface-list_sessions) | function | ×0 | ×0 | Every learn session, most recently updated first. | `src/lib/learnharness.py:100-102` |
| [`rename_session`](#interface-rename_session) | function | ×0 | ×0 | Rename session *session_id* to *title*, returning the title LearnHarness stored (trimmed). | `src/lib/learnharness.py:121-127` |
| [`submit_text_turn`](#interface-submit_text_turn) | function | ×0 | ×0 | Start a turn on *text* in session *session_id*. | `src/lib/learnharness.py:110-118` |

<a id="interface-ContractModel"></a>

**`ContractModel`** · `src/lib/learnharness.py:45-48` · class · ×0 files · ×0 uses

```python
class ContractModel(BaseModel)
```

LearnHarness JSON is camelCase, gigachad's API is snake_case: validate by alias, serialize by field name.

<a id="interface-DEFAULT_URL"></a>

**`DEFAULT_URL`** · `src/lib/learnharness.py:24` · constant · ×0 files · ×0 uses

```python
DEFAULT_URL
```

<a id="interface-DELETE_TIMEOUT_SECONDS"></a>

**`DELETE_TIMEOUT_SECONDS`** · `src/lib/learnharness.py:40` · constant · ×0 files · ×0 uses

```python
DELETE_TIMEOUT_SECONDS
```

<a id="interface-DeleteMode"></a>

**`DeleteMode`** · `src/lib/learnharness.py:71` · constant · ×0 files · ×0 uses

```python
DeleteMode
```

<a id="interface-LearnSession"></a>

**`LearnSession`** · `src/lib/learnharness.py:51-67` · class · ×0 files · ×0 uses

```python
class LearnSession(ContractModel)
```

A learn session: LearnHarness's `ChatListItem`, reduced to what the shell shows (its sidebar row's state included).

<a id="interface-NO_SUCH_SESSION"></a>

**`NO_SUCH_SESSION`** · `src/lib/learnharness.py:42` · constant · ×0 files · ×0 uses

```python
NO_SUCH_SESSION
```

<a id="interface-SessionExport"></a>

**`SessionExport`** · `src/lib/learnharness.py:75-79` · class · ×0 files · ×0 uses

```python
class SessionExport
```

A session as LearnHarness exports it: one Markdown document and the file name it suggests.

<a id="interface-TURN_START_TIMEOUT"></a>

**`TURN_START_TIMEOUT`** · `src/lib/learnharness.py:38` · constant · ×0 files · ×0 uses

```python
TURN_START_TIMEOUT
```

<a id="interface-client"></a>

**`client`** · `src/lib/learnharness.py:26` · constant · ×0 files · ×0 uses

```python
client
```

<a id="interface-create_session"></a>

**`create_session`** · `src/lib/learnharness.py:105-107` · function · ×0 files · ×0 uses

```python
async def create_session(title: str) -> LearnSession
```

A new, empty learn session. LearnHarness stamps it with its current strong model tier.

<a id="interface-delete_session"></a>

**`delete_session`** · `src/lib/learnharness.py:130-145` · function · ×0 files · ×0 uses

```python
async def delete_session(session_id: str, mode: DeleteMode = "preserve-graph") -> None
```

Delete a learn session and its jobs. An unknown session counts as deleted.

*mode* `preserve-graph` keeps its Knowledge in the graph, `delete-nodes` removes its graph traces too (topics only
this session created go, shared ones stay). LearnHarness refuses (409) while a turn or background job of the session
runs. A 404 without LearnHarness's "No such session" (a moved route, another app on the URL) raises
`UpstreamContractError`: nothing counts as deleted that was not.

<a id="interface-export_markdown"></a>

**`export_markdown`** · `src/lib/learnharness.py:152-162` · function · ×0 files · ×0 uses

```python
async def export_markdown(session_id: str) -> SessionExport
```

The whole session as one Markdown document (`GET /api/chats/<id>/markdown`, the sidebar's "Export as Markdown").

An unknown session raises `UpstreamRequestFailed` (404), a body that is no Markdown attachment `UpstreamContractError`.

<a id="interface-learnharness_frame_url"></a>

**`learnharness_frame_url`** · `src/lib/learnharness.py:29-31` · function · ×0 files · ×0 uses

```python
def learnharness_frame_url() -> str
```

Base URL the browser frames LearnHarness from, `GIGACHAD_LEARNHARNESS_FRAME_URL` when it sits behind the Tailnet gate.

<a id="interface-list_sessions"></a>

**`list_sessions`** · `src/lib/learnharness.py:100-102` · function · ×0 files · ×0 uses

```python
async def list_sessions() -> list[LearnSession]
```

Every learn session, most recently updated first.

<a id="interface-rename_session"></a>

**`rename_session`** · `src/lib/learnharness.py:121-127` · function · ×0 files · ×0 uses

```python
async def rename_session(session_id: str, title: str) -> str
```

Rename session *session_id* to *title*, returning the title LearnHarness stored (trimmed).

LearnHarness keeps the session's place in its list. It refuses a blank title (400) and an unknown session (404,
`UpstreamRequestFailed`).

<a id="interface-submit_text_turn"></a>

**`submit_text_turn`** · `src/lib/learnharness.py:110-118` · function · ×0 files · ×0 uses

```python
async def submit_text_turn(session_id: str, text: str) -> None
```

Start a turn on *text* in session *session_id*.

Returns once LearnHarness acknowledged the turn with JSON `{ok: true}`. The turn runs on without a reader.
A refusal (unknown session, no model configured, a turn already running) raises `UpstreamRequestFailed` with its message,
any other 2xx body `UpstreamContractError`.
