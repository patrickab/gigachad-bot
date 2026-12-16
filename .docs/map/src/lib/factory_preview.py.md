# `src/lib/factory_preview.py`

On-demand previews of a factory task's code, and where the browser reaches them.

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/db_schema.py`](db_schema.py.md)
- [`src/lib/factory_task_code.py`](factory_task_code.py.md)
- [`src/lib/git.py`](git.py.md)
- [`src/lib/upstream.py`](upstream.py.md)

## Imported by

- [`src/backend/preview_gate.py`](../backend/preview_gate.py.md)
- [`src/backend/routes/factory.py`](../backend/routes/factory.py.md)
- [`src/backend/routes/factory_preview.py`](../backend/routes/factory_preview.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PREVIEW_PORTS`](#interface-PREVIEW_PORTS) | constant | ×1 | ×1 |  | `src/lib/factory_preview.py:55` |
| [`Preview`](#interface-Preview) | class | ×1 | ×4 | A task's preview as the browser sees it. `url` is on the preview gate, `error` ends with a log tail. | `src/lib/factory_preview.py:91-96` |
| [`PreviewError`](#interface-PreviewError) | class | ×1 | ×1 | A preview could not be started or stopped, or `factory.yaml` is invalid. The message says why. | `src/lib/factory_preview.py:74-75` |
| [`PreviewNotConfigured`](#interface-PreviewNotConfigured) | class | ×1 | ×1 | The workspace's `factory.yaml` has no `preview` section. | `src/lib/factory_preview.py:78-79` |
| [`get_preview`](#interface-get_preview) | function | ×1 | ×1 | The preview of *task_id*, None when none was started or it was stopped. | `src/lib/factory_preview.py:222-231` |
| [`start_preview`](#interface-start_preview) | function | ×1 | ×1 | Start the preview of *task* in a fresh export of its code and answer `starting` at once, `get_preview` tells when it… | `src/lib/factory_preview.py:163-219` |
| [`stop_preview`](#interface-stop_preview) | function | ×1 | ×1 | End the preview of *task_id*: its process groups (SIGTERM, then SIGKILL), its database, its directory. | `src/lib/factory_preview.py:234-243` |
| [`Argv`](#interface-Argv) | constant | ×0 | ×0 |  | `src/lib/factory_preview.py:88` |
| [`CONFIG_NAME`](#interface-CONFIG_NAME) | constant | ×0 | ×0 |  | `src/lib/factory_preview.py:54` |
| [`ConfigModel`](#interface-ConfigModel) | class | ×0 | ×0 | A part of `factory.yaml`. Keys this module does not know are ignored. | `src/lib/factory_preview.py:82-85` |
| [`DATABASE_CONNECT_TIMEOUT_SECONDS`](#interface-DATABASE_CONNECT_TIMEOUT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/factory_preview.py:66` |
| [`DEFAULT_PREVIEW_URL`](#interface-DEFAULT_PREVIEW_URL) | constant | ×0 | ×0 |  | `src/lib/factory_preview.py:56` |
| [`INHERITED_ENVIRONMENT`](#interface-INHERITED_ENVIRONMENT) | constant | ×0 | ×0 |  | `src/lib/factory_preview.py:58` |
| [`KILL_WAIT_SECONDS`](#interface-KILL_WAIT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/factory_preview.py:62` |
| [`LOG_TAIL_BYTES`](#interface-LOG_TAIL_BYTES) | constant | ×0 | ×0 |  | `src/lib/factory_preview.py:63` |
| [`LOOPBACK`](#interface-LOOPBACK) | constant | ×0 | ×0 |  | `src/lib/factory_preview.py:57` |
| [`PreviewConfig`](#interface-PreviewConfig) | class | ×0 | ×0 | The `preview` section of `factory.yaml`. | `src/lib/factory_preview.py:107-122` |
| [`PreviewProcess`](#interface-PreviewProcess) | class | ×0 | ×0 | One process of a preview. Its `name` picks its port (`{port.&lt;name>}`), `ready_url` answers once it serves. | `src/lib/factory_preview.py:99-104` |
| [`PreviewState`](#interface-PreviewState) | class | ×0 | ×0 | What `state.json` keeps of a preview. `ports` holds every process name, `processes` those started so far. | `src/lib/factory_preview.py:136-147` |
| [`ProcessState`](#interface-ProcessState) | class | ×0 | ×0 | A started process. `pid` is also its process group and session, `start_ticks` tells it from a later process with the… | `src/lib/factory_preview.py:125-133` |
| [`READY_REQUEST_TIMEOUT_SECONDS`](#interface-READY_REQUEST_TIMEOUT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/factory_preview.py:59` |
| [`SETUP_TIMEOUT_SECONDS`](#interface-SETUP_TIMEOUT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/factory_preview.py:64` |
| [`TERMINATE_WAIT_SECONDS`](#interface-TERMINATE_WAIT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/factory_preview.py:61` |
| [`preview_gate_url`](#interface-preview_gate_url) | function | ×0 | ×0 | Base URL the browser reaches the preview gate at. | `src/lib/factory_preview.py:150-152` |
| [`through_gate`](#interface-through_gate) | function | ×0 | ×0 | Move a preview's loopback URL onto the preview gate, keeping path and query. Any other URL stays as it is. | `src/lib/factory_preview.py:155-160` |

<a id="interface-PREVIEW_PORTS"></a>

**`PREVIEW_PORTS`** · `src/lib/factory_preview.py:55` · constant · ×1 files · ×1 uses

```python
PREVIEW_PORTS
```

<a id="interface-Preview"></a>

**`Preview`** · `src/lib/factory_preview.py:91-96` · class · ×1 files · ×4 uses

```python
class Preview(BaseModel)
```

A task's preview as the browser sees it. `url` is on the preview gate, `error` ends with a log tail.

<a id="interface-PreviewError"></a>

**`PreviewError`** · `src/lib/factory_preview.py:74-75` · class · ×1 files · ×1 uses

```python
class PreviewError(RuntimeError)
```

A preview could not be started or stopped, or `factory.yaml` is invalid. The message says why.

<a id="interface-PreviewNotConfigured"></a>

**`PreviewNotConfigured`** · `src/lib/factory_preview.py:78-79` · class · ×1 files · ×1 uses

```python
class PreviewNotConfigured(LookupError)
```

The workspace's `factory.yaml` has no `preview` section.

<a id="interface-get_preview"></a>

**`get_preview`** · `src/lib/factory_preview.py:222-231` · function · ×1 files · ×1 uses

```python
def get_preview(task_id: str) -> Preview | None
```

The preview of *task_id*, None when none was started or it was stopped.

`ready` once every `ready_url` answers, `failed` when a process no longer runs or `ready_timeout_s` passed
without all of them answering, else `starting`. A failed preview keeps its logs and ports until it is stopped
or started again.

<a id="interface-start_preview"></a>

**`start_preview`** · `src/lib/factory_preview.py:163-219` · function · ×1 files · ×1 uses

```python
def start_preview(task: FactoryTaskRef) -> Preview
```

Start the preview of *task* in a fresh export of its code and answer `starting` at once, `get_preview` tells when it serves.

A preview that already starts or serves is answered as it is, a failed one is torn down and started again.
`PreviewNotConfigured` without a `preview` section, `PreviewError` when the task's code, a port, the database, a
setup command or a process fails.

<a id="interface-stop_preview"></a>

**`stop_preview`** · `src/lib/factory_preview.py:234-243` · function · ×1 files · ×1 uses

```python
def stop_preview(task_id: str) -> None
```

End the preview of *task_id*: its process groups (SIGTERM, then SIGKILL), its database, its directory.

Nothing to stop is fine. `PreviewError` when the database cannot be dropped: the state stays for another try.

<a id="interface-Argv"></a>

**`Argv`** · `src/lib/factory_preview.py:88` · constant · ×0 files · ×0 uses

```python
Argv
```

<a id="interface-CONFIG_NAME"></a>

**`CONFIG_NAME`** · `src/lib/factory_preview.py:54` · constant · ×0 files · ×0 uses

```python
CONFIG_NAME
```

<a id="interface-ConfigModel"></a>

**`ConfigModel`** · `src/lib/factory_preview.py:82-85` · class · ×0 files · ×0 uses

```python
class ConfigModel(BaseModel)
```

A part of `factory.yaml`. Keys this module does not know are ignored.

<a id="interface-DATABASE_CONNECT_TIMEOUT_SECONDS"></a>

**`DATABASE_CONNECT_TIMEOUT_SECONDS`** · `src/lib/factory_preview.py:66` · constant · ×0 files · ×0 uses

```python
DATABASE_CONNECT_TIMEOUT_SECONDS
```

<a id="interface-DEFAULT_PREVIEW_URL"></a>

**`DEFAULT_PREVIEW_URL`** · `src/lib/factory_preview.py:56` · constant · ×0 files · ×0 uses

```python
DEFAULT_PREVIEW_URL
```

<a id="interface-INHERITED_ENVIRONMENT"></a>

**`INHERITED_ENVIRONMENT`** · `src/lib/factory_preview.py:58` · constant · ×0 files · ×0 uses

```python
INHERITED_ENVIRONMENT
```

<a id="interface-KILL_WAIT_SECONDS"></a>

**`KILL_WAIT_SECONDS`** · `src/lib/factory_preview.py:62` · constant · ×0 files · ×0 uses

```python
KILL_WAIT_SECONDS
```

<a id="interface-LOG_TAIL_BYTES"></a>

**`LOG_TAIL_BYTES`** · `src/lib/factory_preview.py:63` · constant · ×0 files · ×0 uses

```python
LOG_TAIL_BYTES
```

<a id="interface-LOOPBACK"></a>

**`LOOPBACK`** · `src/lib/factory_preview.py:57` · constant · ×0 files · ×0 uses

```python
LOOPBACK
```

<a id="interface-PreviewConfig"></a>

**`PreviewConfig`** · `src/lib/factory_preview.py:107-122` · class · ×0 files · ×0 uses

```python
class PreviewConfig(ConfigModel)
```

The `preview` section of `factory.yaml`.

<a id="interface-PreviewProcess"></a>

**`PreviewProcess`** · `src/lib/factory_preview.py:99-104` · class · ×0 files · ×0 uses

```python
class PreviewProcess(ConfigModel)
```

One process of a preview. Its `name` picks its port (`{port.<name>}`), `ready_url` answers once it serves.

<a id="interface-PreviewState"></a>

**`PreviewState`** · `src/lib/factory_preview.py:136-147` · class · ×0 files · ×0 uses

```python
class PreviewState(BaseModel)
```

What `state.json` keeps of a preview. `ports` holds every process name, `processes` those started so far.

<a id="interface-ProcessState"></a>

**`ProcessState`** · `src/lib/factory_preview.py:125-133` · class · ×0 files · ×0 uses

```python
class ProcessState(BaseModel)
```

A started process. `pid` is also its process group and session, `start_ticks` tells it from a later process
with the same pid.

<a id="interface-READY_REQUEST_TIMEOUT_SECONDS"></a>

**`READY_REQUEST_TIMEOUT_SECONDS`** · `src/lib/factory_preview.py:59` · constant · ×0 files · ×0 uses

```python
READY_REQUEST_TIMEOUT_SECONDS
```

<a id="interface-SETUP_TIMEOUT_SECONDS"></a>

**`SETUP_TIMEOUT_SECONDS`** · `src/lib/factory_preview.py:64` · constant · ×0 files · ×0 uses

```python
SETUP_TIMEOUT_SECONDS
```

<a id="interface-TERMINATE_WAIT_SECONDS"></a>

**`TERMINATE_WAIT_SECONDS`** · `src/lib/factory_preview.py:61` · constant · ×0 files · ×0 uses

```python
TERMINATE_WAIT_SECONDS
```

<a id="interface-preview_gate_url"></a>

**`preview_gate_url`** · `src/lib/factory_preview.py:150-152` · function · ×0 files · ×0 uses

```python
def preview_gate_url() -> str
```

Base URL the browser reaches the preview gate at.

<a id="interface-through_gate"></a>

**`through_gate`** · `src/lib/factory_preview.py:155-160` · function · ×0 files · ×0 uses

```python
def through_gate(url: str) -> str
```

Move a preview's loopback URL onto the preview gate, keeping path and query. Any other URL stays as it is.
