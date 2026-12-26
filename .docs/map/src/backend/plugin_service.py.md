# `src/backend/plugin_service.py`

Separate process that runs the servers of project plugins for all backend workers.
Entry: Plugin service, started by `run-backend.sh` before the workers

A plugin is a page for one project with an optional Python server. Running those servers in one process outside the workers keeps them alive over a backend reload.

Consumes:
- The plugin host library, which starts and calls the plugin servers
- Requests from backend workers over the Unix socket `GIGACHAD_PLUGINS_SOCKET`

Provides:
- Listing and calling a plugin's actions
- A WebSocket that reports the plugin's events while its page is open

Invariants:
- It does no access checks of its own: workers check the browser or genai-host's token, and the socket's folder must be open to the host user only

State:
- The running plugin servers, in memory; they end with this process

Facts:
- Over HTTP an unknown plugin answers 404, a failure inside the plugin 422; the WebSocket of an unknown plugin is closed with code 1008
- At start it stops plugin servers that a killed earlier service left behind
- Results skip FastAPI's serialisation because walking large tables is slow; they must already be plain JSON
- The code that reports events to a page also accepts the workers' remote plugin host

## Directory

- [`src/backend/`](../backend.md)

## Imports

- [`src/backend/http_plumbing.py`](http_plumbing.py.md)
- [`src/lib/foundation/process_owner.py`](../lib/foundation/process_owner.py.md)
- [`src/lib/host_programs/plugin_service.py`](../lib/host_programs/plugin_service.py.md)
- [`src/lib/host_programs/plugins.py`](../lib/host_programs/plugins.py.md)

## Imported by

- [`src/backend/routes/plugins.py`](routes/plugins.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PLUGIN_ERRORS`](#interface-PLUGIN_ERRORS) | constant | ×1 | ×2 |  | `src/backend/plugin_service.py:38` |
| [`report_page`](#interface-report_page) | function | ×1 | ×1 | Report the plugin's events on the accepted *websocket* until its client leaves or *host* is gone. | `src/backend/plugin_service.py:97-115` |
| [`Call`](#interface-Call) | class | ×0 | ×0 |  | `src/backend/plugin_service.py:47-49` |
| [`Target`](#interface-Target) | class | ×0 | ×0 |  | `src/backend/plugin_service.py:41-44` |
| [`actions`](#interface-actions) | function | ×0 | ×0 |  | `src/backend/plugin_service.py:75-77` |
| [`app`](#interface-app) | constant | ×0 | ×0 |  | `src/backend/plugin_service.py:61` |
| [`call`](#interface-call) | function | ×0 | ×0 |  | `src/backend/plugin_service.py:81-83` |
| [`health`](#interface-health) | function | ×0 | ×0 |  | `src/backend/plugin_service.py:65-66` |
| [`lifespan`](#interface-lifespan) | function | ×0 | ×0 |  | `src/backend/plugin_service.py:53-58` |
| [`live`](#interface-live) | function | ×0 | ×0 |  | `src/backend/plugin_service.py:87-94` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/backend/plugin_service.py:36` |

<a id="interface-PLUGIN_ERRORS"></a>

**`PLUGIN_ERRORS`** · `src/backend/plugin_service.py:38` · constant · ×1 files · ×2 uses

```python
PLUGIN_ERRORS
```

<a id="interface-report_page"></a>

**`report_page`** · `src/backend/plugin_service.py:97-115` · function · ×1 files · ×1 uses

```python
async def report_page(websocket: WebSocket, host: PluginHost | RemotePluginHost, plugin: Plugin, project: Path | None) -> None
```

Report the plugin's events on the accepted *websocket* until its client leaves or *host* is gone.

<a id="interface-Call"></a>

**`Call`** · `src/backend/plugin_service.py:47-49` · class · ×0 files · ×0 uses

```python
class Call(Target)
```

<a id="interface-Target"></a>

**`Target`** · `src/backend/plugin_service.py:41-44` · class · ×0 files · ×0 uses

```python
class Target(BaseModel)
```

<a id="interface-actions"></a>

**`actions`** · `src/backend/plugin_service.py:75-77` · function · ×0 files · ×0 uses

```python
async def actions(target: Target) -> JSONResponse
```

<a id="interface-app"></a>

**`app`** · `src/backend/plugin_service.py:61` · constant · ×0 files · ×0 uses

```python
app
```

<a id="interface-call"></a>

**`call`** · `src/backend/plugin_service.py:81-83` · function · ×0 files · ×0 uses

```python
async def call(request: Call) -> JSONResponse
```

<a id="interface-health"></a>

**`health`** · `src/backend/plugin_service.py:65-66` · function · ×0 files · ×0 uses

```python
async def health() -> dict[str, str]
```

<a id="interface-lifespan"></a>

**`lifespan`** · `src/backend/plugin_service.py:53-58` · function · ×0 files · ×0 uses

```python
async def lifespan(_app: FastAPI) -> AsyncIterator[None]
```

<a id="interface-live"></a>

**`live`** · `src/backend/plugin_service.py:87-94` · function · ×0 files · ×0 uses

```python
async def live(websocket: WebSocket, slug: str, name: str, directory: Path | None = None) -> None
```

<a id="interface-log"></a>

**`log`** · `src/backend/plugin_service.py:36` · constant · ×0 files · ×0 uses

```python
log
```
