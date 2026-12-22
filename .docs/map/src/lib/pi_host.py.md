# `src/lib/pi_host.py`

The backend's only client of pi-host: URL, tokens, HTTP plumbing, secrets, memory, browser stream, repository scan.

The backend no longer talks to pi-host's session runtime; what remains is the plumbing the engine client reuses, the gateway URL and tokens, the Memory window's calls to pi-host's user memory routes, the socket to a thread's browser stream, and the disk scan for start folders.

Consumes:
- pi-host HTTP (via lib.upstream's pooled client)
- pi-host's /memory/tree, /memory/topic, /memory/edit (contract user-memory-wiring)
- pi-host's WebSocket /browser/stream?session=<thread id> (contract session-browser)
- pi-host's bearer and gateway token files under XDG_STATE_HOME (or PI_HOST_TOKEN_FILE / PI_GATEWAY_TOKEN_FILE)

Provides:
- _send/_request: authenticated calls with logged failures and validated answers, reused by lib.engine
- PiHostUnavailable (503), PiHostBadResponse (502), PiHostRejected (pi-host's status and body)
- ContractModel: camelCase pydantic base shared by engine and thread routes
- base_url, gateway_url, token, gateway_token
- put_secret_value: hands a thread's secret answered by value to pi-host (PUT /tools/secret-values/{requestId})
- memory_tree, memory_topic, memory_edit with models TopicNode, TopicFact, Topic, EditApplied/EditFailed/EditResults (base MemoryModel) mirroring the user_memory plugin's types
- open_browser_stream: opened websockets connection to a thread's browser stream with the full token, relayed by the threads route; PiHostUnavailable when it cannot be opened
- scan_repositories and repository_name: where sessions may start, stored by lib.repository_index

Invariants:
- Request bodies are never logged: a secret value travels only in put_secret_value's body
- The browser stream URL and token stay server-side: the backend never reaches an agent-browser port, only pi-host
- memory_edit passes edits unchecked: the plugin validates them; a memory refusal keeps pi-host's {code, message} body in PiHostRejected.body

Facts:
- Factory actions are not here: lib.factory_cli runs the factory CLI
- The memory models (MemoryModel, extra="allow") keep fields beyond the contract's types, so a field the plugin adds reaches the browser unchanged; other ContractModels ignore extras
- Tests swap the network via the module-level _transport; the browser stream is a real socket, so tests point GIGACHAD_PI_HOST_URL at a local fake server

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/upstream.py`](upstream.py.md)

## Imported by

- [`src/backend/routes/pi.py`](../backend/routes/pi.py.md)
- [`src/backend/routes/threads.py`](../backend/routes/threads.py.md)
- [`src/backend/routes/tool_server.py`](../backend/routes/tool_server.py.md)
- [`src/lib/completions.py`](completions.py.md)
- [`src/lib/engine.py`](engine.py.md)
- [`src/lib/learnharness_config.py`](learnharness_config.py.md)
- [`src/lib/pi_models.py`](pi_models.py.md)
- [`src/lib/provider_usage.py`](provider_usage.py.md)
- [`src/lib/repository_index.py`](repository_index.py.md)
- [`src/lib/research.py`](research.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ContractModel`](#interface-ContractModel) | class | ×3 | ×67 | pi-host JSON is camelCase and passes through to the browser as camelCase (the Pi feature speaks Pi's shapes). | `src/lib/pi_host.py:83-86` |
| [`Repository`](#interface-Repository) | class | ×1 | ×10 |  | `src/lib/pi_host.py:140-142` |
| [`CHILD_TIMEOUT_SECONDS`](#interface-CHILD_TIMEOUT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/pi_host.py:47` |
| [`DEFAULT_URL`](#interface-DEFAULT_URL) | constant | ×0 | ×0 |  | `src/lib/pi_host.py:43` |
| [`DEV_ROOT`](#interface-DEV_ROOT) | constant | ×0 | ×0 |  | `src/lib/pi_host.py:55` |
| [`EditApplied`](#interface-EditApplied) | class | ×0 | ×0 |  | `src/lib/pi_host.py:124-126` |
| [`EditFailed`](#interface-EditFailed) | class | ×0 | ×0 |  | `src/lib/pi_host.py:129-132` |
| [`EditResults`](#interface-EditResults) | class | ×0 | ×0 |  | `src/lib/pi_host.py:135-136` |
| [`HOME`](#interface-HOME) | constant | ×0 | ×0 |  | `src/lib/pi_host.py:54` |
| [`Health`](#interface-Health) | class | ×0 | ×0 |  | `src/lib/pi_host.py:89-91` |
| [`LABEL`](#interface-LABEL) | constant | ×0 | ×0 |  | `src/lib/pi_host.py:52` |
| [`MemoryModel`](#interface-MemoryModel) | class | ×0 | ×0 | The user memory's shapes (contract user-memory-plugin), mirrored so the frontend's client is typed. | `src/lib/pi_host.py:94-100` |
| [`PiHostBadResponse`](#interface-PiHostBadResponse) | class | ×0 | ×0 | pi-host answered with a shape this adapter does not know, the message names the field. | `src/lib/pi_host.py:71-72` |
| [`PiHostRejected`](#interface-PiHostRejected) | class | ×0 | ×0 | pi-host refused the request: `status` and `body` (its JSON, else its text) are its own. | `src/lib/pi_host.py:75-80` |
| [`PiHostUnavailable`](#interface-PiHostUnavailable) | class | ×0 | ×0 | pi-host does not answer, or its token file is missing (it never started). | `src/lib/pi_host.py:67-68` |
| [`REPOSITORIES_ROOT`](#interface-REPOSITORIES_ROOT) | constant | ×0 | ×0 |  | `src/lib/pi_host.py:53` |
| [`SCAN_DEPTH`](#interface-SCAN_DEPTH) | constant | ×0 | ×0 |  | `src/lib/pi_host.py:56` |
| [`SCAN_SKIP`](#interface-SCAN_SKIP) | constant | ×0 | ×0 |  | `src/lib/pi_host.py:57` |
| [`SLOW_SECONDS`](#interface-SLOW_SECONDS) | constant | ×0 | ×0 |  | `src/lib/pi_host.py:49` |
| [`Topic`](#interface-Topic) | class | ×0 | ×0 |  | `src/lib/pi_host.py:118-121` |
| [`TopicFact`](#interface-TopicFact) | class | ×0 | ×0 |  | `src/lib/pi_host.py:110-115` |
| [`TopicNode`](#interface-TopicNode) | class | ×0 | ×0 |  | `src/lib/pi_host.py:103-107` |
| [`base_url`](#interface-base_url) | function | ×0 | ×0 | Base URL the backend reaches pi-host at (`GIGACHAD_PI_HOST_URL`). | `src/lib/pi_host.py:145-147` |
| [`gateway_token`](#interface-gateway_token) | function | ×0 | ×0 | The gateway-only token (`/v1/*`) pi-host wrote on first start, for sandboxed callers. `PiHostUnavailable` when absent. | `src/lib/pi_host.py:179-189` |
| [`gateway_url`](#interface-gateway_url) | function | ×0 | ×0 | Base URL of pi-host's OpenAI-compatible completion gateway. | `src/lib/pi_host.py:150-152` |
| [`health`](#interface-health) | function | ×0 | ×0 |  | `src/lib/pi_host.py:256-257` |
| [`logger`](#interface-logger) | constant | ×0 | ×0 |  | `src/lib/pi_host.py:51` |
| [`memory_edit`](#interface-memory_edit) | function | ×0 | ×0 | Apply the Memory window's *edits* as the user; pi-host's plugin validates them. | `src/lib/pi_host.py:272-274` |
| [`memory_topic`](#interface-memory_topic) | function | ×0 | ×0 | The user memory's topic *path* with its facts. | `src/lib/pi_host.py:266-269` |
| [`memory_tree`](#interface-memory_tree) | function | ×0 | ×0 | The user memory's topics below *path*, the whole tree without it. | `src/lib/pi_host.py:260-263` |
| [`open_browser_stream`](#interface-open_browser_stream) | function | ×0 | ×0 | pi-host's stream socket of the thread's browser (`/browser/stream`), `PiHostUnavailable` when it cannot be opened. | `src/lib/pi_host.py:277-283` |
| [`put_secret_value`](#interface-put_secret_value) | function | ×0 | ×0 | Hand pi-host the value answering the thread's secret request *request_id*. | `src/lib/pi_host.py:251-253` |
| [`repository_name`](#interface-repository_name) | function | ×0 | ×0 | The name `scan_repositories` gives *folder*: plain `&lt;folder>` directly under `~/git` or `~/dev`, else `&lt;path from ~>`,… | `src/lib/pi_host.py:308-313` |
| [`scan_repositories`](#interface-scan_repositories) | function | ×0 | ×0 | Walk the disk for where a session may start, by name: every folder directly under `~/git`, every folder directly under… | `src/lib/pi_host.py:316-331` |
| [`token`](#interface-token) | function | ×0 | ×0 | The shared bearer token pi-host wrote on first start, `PiHostUnavailable` when there is none. | `src/lib/pi_host.py:162-176` |

<a id="interface-ContractModel"></a>

**`ContractModel`** · `src/lib/pi_host.py:83-86` · class · ×3 files · ×67 uses

```python
class ContractModel(BaseModel)
```

pi-host JSON is camelCase and passes through to the browser as camelCase (the Pi feature speaks Pi's shapes).

<a id="interface-Repository"></a>

**`Repository`** · `src/lib/pi_host.py:140-142` · class · ×1 files · ×10 uses

```python
class Repository
```

<a id="interface-CHILD_TIMEOUT_SECONDS"></a>

**`CHILD_TIMEOUT_SECONDS`** · `src/lib/pi_host.py:47` · constant · ×0 files · ×0 uses

```python
CHILD_TIMEOUT_SECONDS
```

<a id="interface-DEFAULT_URL"></a>

**`DEFAULT_URL`** · `src/lib/pi_host.py:43` · constant · ×0 files · ×0 uses

```python
DEFAULT_URL
```

<a id="interface-DEV_ROOT"></a>

**`DEV_ROOT`** · `src/lib/pi_host.py:55` · constant · ×0 files · ×0 uses

```python
DEV_ROOT
```

<a id="interface-EditApplied"></a>

**`EditApplied`** · `src/lib/pi_host.py:124-126` · class · ×0 files · ×0 uses

```python
class EditApplied(MemoryModel)
```

<a id="interface-EditFailed"></a>

**`EditFailed`** · `src/lib/pi_host.py:129-132` · class · ×0 files · ×0 uses

```python
class EditFailed(MemoryModel)
```

<a id="interface-EditResults"></a>

**`EditResults`** · `src/lib/pi_host.py:135-136` · class · ×0 files · ×0 uses

```python
class EditResults(MemoryModel)
```

<a id="interface-HOME"></a>

**`HOME`** · `src/lib/pi_host.py:54` · constant · ×0 files · ×0 uses

```python
HOME
```

<a id="interface-Health"></a>

**`Health`** · `src/lib/pi_host.py:89-91` · class · ×0 files · ×0 uses

```python
class Health(ContractModel)
```

<a id="interface-LABEL"></a>

**`LABEL`** · `src/lib/pi_host.py:52` · constant · ×0 files · ×0 uses

```python
LABEL
```

<a id="interface-MemoryModel"></a>

**`MemoryModel`** · `src/lib/pi_host.py:94-100` · class · ×0 files · ×0 uses

```python
class MemoryModel(ContractModel)
```

The user memory's shapes (contract user-memory-plugin), mirrored so the frontend's client is typed.

Fields the plugin adds later pass through to the browser unchanged.

<a id="interface-PiHostBadResponse"></a>

**`PiHostBadResponse`** · `src/lib/pi_host.py:71-72` · class · ×0 files · ×0 uses

```python
class PiHostBadResponse(UpstreamContractError)
```

pi-host answered with a shape this adapter does not know, the message names the field.

<a id="interface-PiHostRejected"></a>

**`PiHostRejected`** · `src/lib/pi_host.py:75-80` · class · ×0 files · ×0 uses

```python
class PiHostRejected(UpstreamRequestFailed)
```

pi-host refused the request: `status` and `body` (its JSON, else its text) are its own.

<a id="interface-PiHostUnavailable"></a>

**`PiHostUnavailable`** · `src/lib/pi_host.py:67-68` · class · ×0 files · ×0 uses

```python
class PiHostUnavailable(UpstreamUnavailable)
```

pi-host does not answer, or its token file is missing (it never started).

<a id="interface-REPOSITORIES_ROOT"></a>

**`REPOSITORIES_ROOT`** · `src/lib/pi_host.py:53` · constant · ×0 files · ×0 uses

```python
REPOSITORIES_ROOT
```

<a id="interface-SCAN_DEPTH"></a>

**`SCAN_DEPTH`** · `src/lib/pi_host.py:56` · constant · ×0 files · ×0 uses

```python
SCAN_DEPTH
```

<a id="interface-SCAN_SKIP"></a>

**`SCAN_SKIP`** · `src/lib/pi_host.py:57` · constant · ×0 files · ×0 uses

```python
SCAN_SKIP
```

<a id="interface-SLOW_SECONDS"></a>

**`SLOW_SECONDS`** · `src/lib/pi_host.py:49` · constant · ×0 files · ×0 uses

```python
SLOW_SECONDS
```

<a id="interface-Topic"></a>

**`Topic`** · `src/lib/pi_host.py:118-121` · class · ×0 files · ×0 uses

```python
class Topic(MemoryModel)
```

<a id="interface-TopicFact"></a>

**`TopicFact`** · `src/lib/pi_host.py:110-115` · class · ×0 files · ×0 uses

```python
class TopicFact(MemoryModel)
```

<a id="interface-TopicNode"></a>

**`TopicNode`** · `src/lib/pi_host.py:103-107` · class · ×0 files · ×0 uses

```python
class TopicNode(MemoryModel)
```

<a id="interface-base_url"></a>

**`base_url`** · `src/lib/pi_host.py:145-147` · function · ×0 files · ×0 uses

```python
def base_url() -> str
```

Base URL the backend reaches pi-host at (`GIGACHAD_PI_HOST_URL`).

<a id="interface-gateway_token"></a>

**`gateway_token`** · `src/lib/pi_host.py:179-189` · function · ×0 files · ×0 uses

```python
def gateway_token() -> str
```

The gateway-only token (`/v1/*`) pi-host wrote on first start, for sandboxed callers. `PiHostUnavailable` when absent.

<a id="interface-gateway_url"></a>

**`gateway_url`** · `src/lib/pi_host.py:150-152` · function · ×0 files · ×0 uses

```python
def gateway_url() -> str
```

Base URL of pi-host's OpenAI-compatible completion gateway.

<a id="interface-health"></a>

**`health`** · `src/lib/pi_host.py:256-257` · function · ×0 files · ×0 uses

```python
async def health() -> Health
```

<a id="interface-logger"></a>

**`logger`** · `src/lib/pi_host.py:51` · constant · ×0 files · ×0 uses

```python
logger
```

<a id="interface-memory_edit"></a>

**`memory_edit`** · `src/lib/pi_host.py:272-274` · function · ×0 files · ×0 uses

```python
async def memory_edit(edits: list[object]) -> EditResults
```

Apply the Memory window's *edits* as the user; pi-host's plugin validates them.

<a id="interface-memory_topic"></a>

**`memory_topic`** · `src/lib/pi_host.py:266-269` · function · ×0 files · ×0 uses

```python
async def memory_topic(path: str | None) -> Topic
```

The user memory's topic *path* with its facts.

<a id="interface-memory_tree"></a>

**`memory_tree`** · `src/lib/pi_host.py:260-263` · function · ×0 files · ×0 uses

```python
async def memory_tree(path: str | None) -> list[TopicNode]
```

The user memory's topics below *path*, the whole tree without it.

<a id="interface-open_browser_stream"></a>

**`open_browser_stream`** · `src/lib/pi_host.py:277-283` · function · ×0 files · ×0 uses

```python
async def open_browser_stream(thread_id: str) -> ClientConnection
```

pi-host's stream socket of the thread's browser (`/browser/stream`), `PiHostUnavailable` when it cannot be opened.

<a id="interface-put_secret_value"></a>

**`put_secret_value`** · `src/lib/pi_host.py:251-253` · function · ×0 files · ×0 uses

```python
async def put_secret_value(request_id: str, thread_id: str, value: str) -> None
```

Hand pi-host the value answering the thread's secret request *request_id*.

<a id="interface-repository_name"></a>

**`repository_name`** · `src/lib/pi_host.py:308-313` · function · ×0 files · ×0 uses

```python
def repository_name(folder: Path) -> str
```

The name `scan_repositories` gives *folder*: plain `<folder>` directly under `~/git` or `~/dev`, else
`<path from ~>`, the absolute path outside `~`.

<a id="interface-scan_repositories"></a>

**`scan_repositories`** · `src/lib/pi_host.py:316-331` · function · ×0 files · ×0 uses

```python
def scan_repositories() -> list[Repository]
```

Walk the disk for where a session may start, by name: every folder directly under `~/git`, every folder
directly under `~/dev` and every Git checkout found within `SCAN_DEPTH` levels of `~` (names: `repository_name`).

- Takes seconds on a full home folder: requests read the stored list (`repository_index`), never this

<a id="interface-token"></a>

**`token`** · `src/lib/pi_host.py:162-176` · function · ×0 files · ×0 uses

```python
def token() -> str
```

The shared bearer token pi-host wrote on first start, `PiHostUnavailable` when there is none.
