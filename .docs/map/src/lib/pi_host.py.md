# `src/lib/pi_host.py`

The backend's only client of pi-host: URL, tokens, HTTP plumbing, secrets, memory calls and browser stream.

Holds only what talks to pi-host: the plumbing the engine client reuses, the gateway URL and tokens, the Memory window's calls to pi-host's user memory routes and the socket to a thread's browser stream. The disk scan for start folders lives in lib.repository_index.

Consumes:
- pi-host HTTP (via lib.upstream's pooled client)
- pi-host's /memory/tree, /memory/topic, /memory/edit (contract user-memory-wiring)
- pi-host's WebSocket /browser/stream?session=<thread id> (contract session-browser)
- pi-host's bearer and gateway token files in config.state_dir() (or PI_HOST_TOKEN_FILE / PI_GATEWAY_TOKEN_FILE)

Provides:
- _send/_request: authenticated calls with logged failures and validated answers, reused by lib.engine
- PiHostUnavailable (503), PiHostBadResponse (502), PiHostRejected (pi-host's status and body)
- ContractModel: camelCase pydantic base shared by engine and thread routes
- base_url, gateway_url, token, gateway_token
- put_secret_value: hands a thread's secret answered by value to pi-host (PUT /tools/secret-values/{requestId})
- memory_tree, memory_topic, memory_edit with models mirroring the user_memory plugin's types
- open_browser_stream: websockets connection to a thread's browser stream with the full token; PiHostUnavailable when it cannot be opened

Invariants:
- Request bodies are never logged: a secret value travels only in put_secret_value's body
- The browser stream URL and token stay server-side: the backend never reaches an agent-browser port, only pi-host
- memory_edit passes edits unchecked: the plugin validates them; a memory refusal keeps pi-host's {code, message} body in PiHostRejected.body

Facts:
- Factory actions are not here: lib.factory_cli runs the factory CLI
- The memory models (MemoryModel, extra="allow") keep fields beyond the contract's types; other ContractModels ignore extras
- Tests swap the network via the module-level _transport; the browser stream is a real socket, so tests point GIGACHAD_PI_HOST_URL at a local fake server

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/config.py`](../config.py.md)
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
- [`src/lib/research.py`](research.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ContractModel`](#interface-ContractModel) | class | ×3 | ×64 | pi-host JSON is camelCase and passes through to the browser as camelCase (the Pi feature speaks Pi's shapes). | `src/lib/pi_host.py:74-77` |
| [`DEFAULT_URL`](#interface-DEFAULT_URL) | constant | ×0 | ×0 |  | `src/lib/pi_host.py:43` |
| [`EditApplied`](#interface-EditApplied) | class | ×0 | ×0 |  | `src/lib/pi_host.py:110-112` |
| [`EditFailed`](#interface-EditFailed) | class | ×0 | ×0 |  | `src/lib/pi_host.py:115-118` |
| [`EditResults`](#interface-EditResults) | class | ×0 | ×0 |  | `src/lib/pi_host.py:121-122` |
| [`LABEL`](#interface-LABEL) | constant | ×0 | ×0 |  | `src/lib/pi_host.py:48` |
| [`MemoryModel`](#interface-MemoryModel) | class | ×0 | ×0 | The user memory's shapes (contract user-memory-plugin), mirrored so the frontend's client is typed. | `src/lib/pi_host.py:80-86` |
| [`PiHostBadResponse`](#interface-PiHostBadResponse) | class | ×0 | ×0 | pi-host answered with a shape this adapter does not know, the message names the field. | `src/lib/pi_host.py:62-63` |
| [`PiHostRejected`](#interface-PiHostRejected) | class | ×0 | ×0 | pi-host refused the request: `status` and `body` (its JSON, else its text) are its own. | `src/lib/pi_host.py:66-71` |
| [`PiHostUnavailable`](#interface-PiHostUnavailable) | class | ×0 | ×0 | pi-host does not answer, or its token file is missing (it never started). | `src/lib/pi_host.py:58-59` |
| [`SLOW_SECONDS`](#interface-SLOW_SECONDS) | constant | ×0 | ×0 |  | `src/lib/pi_host.py:45` |
| [`Topic`](#interface-Topic) | class | ×0 | ×0 |  | `src/lib/pi_host.py:104-107` |
| [`TopicFact`](#interface-TopicFact) | class | ×0 | ×0 |  | `src/lib/pi_host.py:96-101` |
| [`TopicNode`](#interface-TopicNode) | class | ×0 | ×0 |  | `src/lib/pi_host.py:89-93` |
| [`base_url`](#interface-base_url) | function | ×0 | ×0 | Base URL the backend reaches pi-host at (`GIGACHAD_PI_HOST_URL`). | `src/lib/pi_host.py:125-127` |
| [`gateway_token`](#interface-gateway_token) | function | ×0 | ×0 | The gateway-only token (`/v1/*`) pi-host wrote on first start, for sandboxed callers. `PiHostUnavailable` when absent. | `src/lib/pi_host.py:158-167` |
| [`gateway_url`](#interface-gateway_url) | function | ×0 | ×0 | Base URL of pi-host's OpenAI-compatible completion gateway. | `src/lib/pi_host.py:130-132` |
| [`logger`](#interface-logger) | constant | ×0 | ×0 |  | `src/lib/pi_host.py:47` |
| [`memory_edit`](#interface-memory_edit) | function | ×0 | ×0 | Apply the Memory window's *edits* as the user; pi-host's plugin validates them. | `src/lib/pi_host.py:246-248` |
| [`memory_topic`](#interface-memory_topic) | function | ×0 | ×0 | The user memory's topic *path* with its facts. | `src/lib/pi_host.py:240-243` |
| [`memory_tree`](#interface-memory_tree) | function | ×0 | ×0 | The user memory's topics below *path*, the whole tree without it. | `src/lib/pi_host.py:234-237` |
| [`open_browser_stream`](#interface-open_browser_stream) | function | ×0 | ×0 | pi-host's stream socket of the thread's browser (`/browser/stream`), `PiHostUnavailable` when it cannot be opened. | `src/lib/pi_host.py:251-257` |
| [`put_secret_value`](#interface-put_secret_value) | function | ×0 | ×0 | Hand pi-host the value answering the thread's secret request *request_id*. | `src/lib/pi_host.py:229-231` |
| [`token`](#interface-token) | function | ×0 | ×0 | The shared bearer token pi-host wrote on first start, `PiHostUnavailable` when there is none. | `src/lib/pi_host.py:141-155` |

<a id="interface-ContractModel"></a>

**`ContractModel`** · `src/lib/pi_host.py:74-77` · class · ×3 files · ×64 uses

```python
class ContractModel(BaseModel)
```

pi-host JSON is camelCase and passes through to the browser as camelCase (the Pi feature speaks Pi's shapes).

<a id="interface-DEFAULT_URL"></a>

**`DEFAULT_URL`** · `src/lib/pi_host.py:43` · constant · ×0 files · ×0 uses

```python
DEFAULT_URL
```

<a id="interface-EditApplied"></a>

**`EditApplied`** · `src/lib/pi_host.py:110-112` · class · ×0 files · ×0 uses

```python
class EditApplied(MemoryModel)
```

<a id="interface-EditFailed"></a>

**`EditFailed`** · `src/lib/pi_host.py:115-118` · class · ×0 files · ×0 uses

```python
class EditFailed(MemoryModel)
```

<a id="interface-EditResults"></a>

**`EditResults`** · `src/lib/pi_host.py:121-122` · class · ×0 files · ×0 uses

```python
class EditResults(MemoryModel)
```

<a id="interface-LABEL"></a>

**`LABEL`** · `src/lib/pi_host.py:48` · constant · ×0 files · ×0 uses

```python
LABEL
```

<a id="interface-MemoryModel"></a>

**`MemoryModel`** · `src/lib/pi_host.py:80-86` · class · ×0 files · ×0 uses

```python
class MemoryModel(ContractModel)
```

The user memory's shapes (contract user-memory-plugin), mirrored so the frontend's client is typed.

Fields the plugin adds later pass through to the browser unchanged.

<a id="interface-PiHostBadResponse"></a>

**`PiHostBadResponse`** · `src/lib/pi_host.py:62-63` · class · ×0 files · ×0 uses

```python
class PiHostBadResponse(UpstreamContractError)
```

pi-host answered with a shape this adapter does not know, the message names the field.

<a id="interface-PiHostRejected"></a>

**`PiHostRejected`** · `src/lib/pi_host.py:66-71` · class · ×0 files · ×0 uses

```python
class PiHostRejected(UpstreamRequestFailed)
```

pi-host refused the request: `status` and `body` (its JSON, else its text) are its own.

<a id="interface-PiHostUnavailable"></a>

**`PiHostUnavailable`** · `src/lib/pi_host.py:58-59` · class · ×0 files · ×0 uses

```python
class PiHostUnavailable(UpstreamUnavailable)
```

pi-host does not answer, or its token file is missing (it never started).

<a id="interface-SLOW_SECONDS"></a>

**`SLOW_SECONDS`** · `src/lib/pi_host.py:45` · constant · ×0 files · ×0 uses

```python
SLOW_SECONDS
```

<a id="interface-Topic"></a>

**`Topic`** · `src/lib/pi_host.py:104-107` · class · ×0 files · ×0 uses

```python
class Topic(MemoryModel)
```

<a id="interface-TopicFact"></a>

**`TopicFact`** · `src/lib/pi_host.py:96-101` · class · ×0 files · ×0 uses

```python
class TopicFact(MemoryModel)
```

<a id="interface-TopicNode"></a>

**`TopicNode`** · `src/lib/pi_host.py:89-93` · class · ×0 files · ×0 uses

```python
class TopicNode(MemoryModel)
```

<a id="interface-base_url"></a>

**`base_url`** · `src/lib/pi_host.py:125-127` · function · ×0 files · ×0 uses

```python
def base_url() -> str
```

Base URL the backend reaches pi-host at (`GIGACHAD_PI_HOST_URL`).

<a id="interface-gateway_token"></a>

**`gateway_token`** · `src/lib/pi_host.py:158-167` · function · ×0 files · ×0 uses

```python
def gateway_token() -> str
```

The gateway-only token (`/v1/*`) pi-host wrote on first start, for sandboxed callers. `PiHostUnavailable` when absent.

<a id="interface-gateway_url"></a>

**`gateway_url`** · `src/lib/pi_host.py:130-132` · function · ×0 files · ×0 uses

```python
def gateway_url() -> str
```

Base URL of pi-host's OpenAI-compatible completion gateway.

<a id="interface-logger"></a>

**`logger`** · `src/lib/pi_host.py:47` · constant · ×0 files · ×0 uses

```python
logger
```

<a id="interface-memory_edit"></a>

**`memory_edit`** · `src/lib/pi_host.py:246-248` · function · ×0 files · ×0 uses

```python
async def memory_edit(edits: list[object]) -> EditResults
```

Apply the Memory window's *edits* as the user; pi-host's plugin validates them.

<a id="interface-memory_topic"></a>

**`memory_topic`** · `src/lib/pi_host.py:240-243` · function · ×0 files · ×0 uses

```python
async def memory_topic(path: str | None) -> Topic
```

The user memory's topic *path* with its facts.

<a id="interface-memory_tree"></a>

**`memory_tree`** · `src/lib/pi_host.py:234-237` · function · ×0 files · ×0 uses

```python
async def memory_tree(path: str | None) -> list[TopicNode]
```

The user memory's topics below *path*, the whole tree without it.

<a id="interface-open_browser_stream"></a>

**`open_browser_stream`** · `src/lib/pi_host.py:251-257` · function · ×0 files · ×0 uses

```python
async def open_browser_stream(thread_id: str) -> ClientConnection
```

pi-host's stream socket of the thread's browser (`/browser/stream`), `PiHostUnavailable` when it cannot be opened.

<a id="interface-put_secret_value"></a>

**`put_secret_value`** · `src/lib/pi_host.py:229-231` · function · ×0 files · ×0 uses

```python
async def put_secret_value(request_id: str, thread_id: str, value: str) -> None
```

Hand pi-host the value answering the thread's secret request *request_id*.

<a id="interface-token"></a>

**`token`** · `src/lib/pi_host.py:141-155` · function · ×0 files · ×0 uses

```python
def token() -> str
```

The shared bearer token pi-host wrote on first start, `PiHostUnavailable` when there is none.
