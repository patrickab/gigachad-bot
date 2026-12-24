# `src/lib/genai_host.py`

Server-to-server client for genai-host, the Bun service that serves the completion gateway, the engine and the tool…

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
- [`src/lib/pi_models.py`](pi_models.py.md)
- [`src/lib/provider_usage.py`](provider_usage.py.md)
- [`src/lib/research.py`](research.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ContractModel`](#interface-ContractModel) | class | ×3 | ×75 | genai-host JSON is camelCase and passes through to the browser as camelCase (the Pi feature speaks Pi's shapes). | `src/lib/genai_host.py:80-83` |
| [`DEFAULT_URL`](#interface-DEFAULT_URL) | constant | ×0 | ×0 |  | `src/lib/genai_host.py:43` |
| [`EditApplied`](#interface-EditApplied) | class | ×0 | ×0 |  | `src/lib/genai_host.py:116-118` |
| [`EditFailed`](#interface-EditFailed) | class | ×0 | ×0 |  | `src/lib/genai_host.py:121-124` |
| [`EditResults`](#interface-EditResults) | class | ×0 | ×0 |  | `src/lib/genai_host.py:127-128` |
| [`GenaiHostBadResponse`](#interface-GenaiHostBadResponse) | class | ×0 | ×0 | genai-host answered with a shape this adapter does not know, the message names the field. | `src/lib/genai_host.py:68-69` |
| [`GenaiHostRejected`](#interface-GenaiHostRejected) | class | ×0 | ×0 | genai-host refused the request: `status` and `body` (its JSON, else its text) are its own. | `src/lib/genai_host.py:72-77` |
| [`GenaiHostUnavailable`](#interface-GenaiHostUnavailable) | class | ×0 | ×0 | genai-host does not answer, or its token file is missing (it never started). | `src/lib/genai_host.py:60-61` |
| [`GenaiHostUnreached`](#interface-GenaiHostUnreached) | class | ×0 | ×0 | The request never got to genai-host, so it had no effect there. | `src/lib/genai_host.py:64-65` |
| [`LABEL`](#interface-LABEL) | constant | ×0 | ×0 |  | `src/lib/genai_host.py:48` |
| [`MemoryModel`](#interface-MemoryModel) | class | ×0 | ×0 | The user memory's shapes (contract user-memory-plugin), mirrored so the frontend's client is typed. | `src/lib/genai_host.py:86-92` |
| [`SLOW_SECONDS`](#interface-SLOW_SECONDS) | constant | ×0 | ×0 |  | `src/lib/genai_host.py:45` |
| [`Topic`](#interface-Topic) | class | ×0 | ×0 |  | `src/lib/genai_host.py:110-113` |
| [`TopicFact`](#interface-TopicFact) | class | ×0 | ×0 |  | `src/lib/genai_host.py:102-107` |
| [`TopicNode`](#interface-TopicNode) | class | ×0 | ×0 |  | `src/lib/genai_host.py:95-99` |
| [`base_url`](#interface-base_url) | function | ×0 | ×0 | Base URL the backend reaches genai-host at (`GIGACHAD_GENAI_HOST_URL`). | `src/lib/genai_host.py:131-133` |
| [`gateway_token`](#interface-gateway_token) | function | ×0 | ×0 | The gateway-only token (`/v1/*`) genai-host wrote on first start, for sandboxed callers. `GenaiHostUnavailable` when… | `src/lib/genai_host.py:164-173` |
| [`gateway_url`](#interface-gateway_url) | function | ×0 | ×0 | Base URL of genai-host's OpenAI-compatible completion gateway. | `src/lib/genai_host.py:136-138` |
| [`logger`](#interface-logger) | constant | ×0 | ×0 |  | `src/lib/genai_host.py:47` |
| [`memory_edit`](#interface-memory_edit) | function | ×0 | ×0 | Apply the Memory window's *edits* as the user; genai-host's plugin validates them. | `src/lib/genai_host.py:253-255` |
| [`memory_topic`](#interface-memory_topic) | function | ×0 | ×0 | The user memory's topic *path* with its facts. | `src/lib/genai_host.py:247-250` |
| [`memory_tree`](#interface-memory_tree) | function | ×0 | ×0 | The user memory's topics below *path*, the whole tree without it. | `src/lib/genai_host.py:241-244` |
| [`open_browser_stream`](#interface-open_browser_stream) | function | ×0 | ×0 | genai-host's stream socket of the thread's browser (`/browser/stream`), `GenaiHostUnavailable` when it cannot be opened. | `src/lib/genai_host.py:258-264` |
| [`put_secret_value`](#interface-put_secret_value) | function | ×0 | ×0 | Hand genai-host the value answering the thread's secret request *request_id*. | `src/lib/genai_host.py:236-238` |
| [`token`](#interface-token) | function | ×0 | ×0 | The shared bearer token genai-host wrote on first start, `GenaiHostUnavailable` when there is none. | `src/lib/genai_host.py:147-161` |

<a id="interface-ContractModel"></a>

**`ContractModel`** · `src/lib/genai_host.py:80-83` · class · ×3 files · ×75 uses

```python
class ContractModel(BaseModel)
```

genai-host JSON is camelCase and passes through to the browser as camelCase (the Pi feature speaks Pi's shapes).

<a id="interface-DEFAULT_URL"></a>

**`DEFAULT_URL`** · `src/lib/genai_host.py:43` · constant · ×0 files · ×0 uses

```python
DEFAULT_URL
```

<a id="interface-EditApplied"></a>

**`EditApplied`** · `src/lib/genai_host.py:116-118` · class · ×0 files · ×0 uses

```python
class EditApplied(MemoryModel)
```

<a id="interface-EditFailed"></a>

**`EditFailed`** · `src/lib/genai_host.py:121-124` · class · ×0 files · ×0 uses

```python
class EditFailed(MemoryModel)
```

<a id="interface-EditResults"></a>

**`EditResults`** · `src/lib/genai_host.py:127-128` · class · ×0 files · ×0 uses

```python
class EditResults(MemoryModel)
```

<a id="interface-GenaiHostBadResponse"></a>

**`GenaiHostBadResponse`** · `src/lib/genai_host.py:68-69` · class · ×0 files · ×0 uses

```python
class GenaiHostBadResponse(UpstreamContractError)
```

genai-host answered with a shape this adapter does not know, the message names the field.

<a id="interface-GenaiHostRejected"></a>

**`GenaiHostRejected`** · `src/lib/genai_host.py:72-77` · class · ×0 files · ×0 uses

```python
class GenaiHostRejected(UpstreamRequestFailed)
```

genai-host refused the request: `status` and `body` (its JSON, else its text) are its own.

<a id="interface-GenaiHostUnavailable"></a>

**`GenaiHostUnavailable`** · `src/lib/genai_host.py:60-61` · class · ×0 files · ×0 uses

```python
class GenaiHostUnavailable(UpstreamUnavailable)
```

genai-host does not answer, or its token file is missing (it never started).

<a id="interface-GenaiHostUnreached"></a>

**`GenaiHostUnreached`** · `src/lib/genai_host.py:64-65` · class · ×0 files · ×0 uses

```python
class GenaiHostUnreached(GenaiHostUnavailable)
```

The request never got to genai-host, so it had no effect there.

<a id="interface-LABEL"></a>

**`LABEL`** · `src/lib/genai_host.py:48` · constant · ×0 files · ×0 uses

```python
LABEL
```

<a id="interface-MemoryModel"></a>

**`MemoryModel`** · `src/lib/genai_host.py:86-92` · class · ×0 files · ×0 uses

```python
class MemoryModel(ContractModel)
```

The user memory's shapes (contract user-memory-plugin), mirrored so the frontend's client is typed.

Fields the plugin adds later pass through to the browser unchanged.

<a id="interface-SLOW_SECONDS"></a>

**`SLOW_SECONDS`** · `src/lib/genai_host.py:45` · constant · ×0 files · ×0 uses

```python
SLOW_SECONDS
```

<a id="interface-Topic"></a>

**`Topic`** · `src/lib/genai_host.py:110-113` · class · ×0 files · ×0 uses

```python
class Topic(MemoryModel)
```

<a id="interface-TopicFact"></a>

**`TopicFact`** · `src/lib/genai_host.py:102-107` · class · ×0 files · ×0 uses

```python
class TopicFact(MemoryModel)
```

<a id="interface-TopicNode"></a>

**`TopicNode`** · `src/lib/genai_host.py:95-99` · class · ×0 files · ×0 uses

```python
class TopicNode(MemoryModel)
```

<a id="interface-base_url"></a>

**`base_url`** · `src/lib/genai_host.py:131-133` · function · ×0 files · ×0 uses

```python
def base_url() -> str
```

Base URL the backend reaches genai-host at (`GIGACHAD_GENAI_HOST_URL`).

<a id="interface-gateway_token"></a>

**`gateway_token`** · `src/lib/genai_host.py:164-173` · function · ×0 files · ×0 uses

```python
def gateway_token() -> str
```

The gateway-only token (`/v1/*`) genai-host wrote on first start, for sandboxed callers. `GenaiHostUnavailable` when absent.

<a id="interface-gateway_url"></a>

**`gateway_url`** · `src/lib/genai_host.py:136-138` · function · ×0 files · ×0 uses

```python
def gateway_url() -> str
```

Base URL of genai-host's OpenAI-compatible completion gateway.

<a id="interface-logger"></a>

**`logger`** · `src/lib/genai_host.py:47` · constant · ×0 files · ×0 uses

```python
logger
```

<a id="interface-memory_edit"></a>

**`memory_edit`** · `src/lib/genai_host.py:253-255` · function · ×0 files · ×0 uses

```python
async def memory_edit(edits: list[object]) -> EditResults
```

Apply the Memory window's *edits* as the user; genai-host's plugin validates them.

<a id="interface-memory_topic"></a>

**`memory_topic`** · `src/lib/genai_host.py:247-250` · function · ×0 files · ×0 uses

```python
async def memory_topic(path: str | None) -> Topic
```

The user memory's topic *path* with its facts.

<a id="interface-memory_tree"></a>

**`memory_tree`** · `src/lib/genai_host.py:241-244` · function · ×0 files · ×0 uses

```python
async def memory_tree(path: str | None) -> list[TopicNode]
```

The user memory's topics below *path*, the whole tree without it.

<a id="interface-open_browser_stream"></a>

**`open_browser_stream`** · `src/lib/genai_host.py:258-264` · function · ×0 files · ×0 uses

```python
async def open_browser_stream(thread_id: str) -> ClientConnection
```

genai-host's stream socket of the thread's browser (`/browser/stream`), `GenaiHostUnavailable` when it cannot be opened.

<a id="interface-put_secret_value"></a>

**`put_secret_value`** · `src/lib/genai_host.py:236-238` · function · ×0 files · ×0 uses

```python
async def put_secret_value(request_id: str, thread_id: str, value: str) -> None
```

Hand genai-host the value answering the thread's secret request *request_id*.

<a id="interface-token"></a>

**`token`** · `src/lib/genai_host.py:147-161` · function · ×0 files · ×0 uses

```python
def token() -> str
```

The shared bearer token genai-host wrote on first start, `GenaiHostUnavailable` when there is none.
