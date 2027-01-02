# `src/lib/factory_client/factory_cli.py`

Runs the agent factory's actions for the backend, one `factory` command process per call.

A release of the factory takes effect on the next call without a backend restart. Equal calls of a few reads share one run.

Consumes:
- The `factory` command (`AGENT_FACTORY_CLI`, else on PATH), with an action's params as JSON on stdin and one JSON document as answer
- `GIGACHAD_MAIN_CHECKOUT`, if set, as the folder the command runs in
- The backend's environment without its backend-only variables, plus the origin as `PI_SESSION_ID`
- The performance recorder, for the duration of each command run

Provides:
- An action's result, or the factory's refusal as an exception with its code
- Validation of a result as a caller's model; another shape is an upstream contract error
- A `child.factory` performance record per command run, named by the action alone

Facts:
- The factory takes its repository from the folder it runs in, and a preview's own code is no git checkout: a preview names the main checkout in `GIGACHAD_MAIN_CHECKOUT`; unset, the command runs in the backend's working folder
- Every call pays the command's process start
- Only `waves.list`, `tasks.list`, `brainstorm.get` and `brainstorm.details` are coalesced; workspace calls are not
- A run the command ends with a refusal is recorded with outcome `ok`: only a timeout, a failed start or a cancellation changes it

## Directory

- [`src/lib/factory_client/`](../factory_client.md)

## Imports

- [`src/lib/foundation/heavy_jobs.py`](../foundation/heavy_jobs.py.md)
- [`src/lib/foundation/perf.py`](../foundation/perf.py.md)
- [`src/lib/foundation/process_owner.py`](../foundation/process_owner.py.md)
- [`src/lib/foundation/upstream.py`](../foundation/upstream.py.md)

## Imported by

- [`perf/factory_export.py`](../../../perf/factory_export.py.md)
- [`perf/session_cleanup.py`](../../../perf/session_cleanup.py.md)
- [`src/backend/routes/factory.py`](../../backend/routes/factory.py.md)
- [`src/backend/routes/thread_workspace.py`](../../backend/routes/thread_workspace.py.md)
- [`src/backend/routes/tool_server.py`](../../backend/routes/tool_server.py.md)
- [`src/lib/factory_client/factory_workspaces.py`](factory_workspaces.py.md)
- [`src/lib/factory_client/mounted_repositories.py`](mounted_repositories.py.md)
- [`src/lib/factory_client/plan_starts.py`](plan_starts.py.md)
- [`src/lib/previews/preview_cleanup.py`](../previews/preview_cleanup.py.md)
- [`src/lib/threads/decisions.py`](../threads/decisions.py.md)
- [`src/lib/threads/spare_threads.py`](../threads/spare_threads.py.md)
- [`src/lib/threads/thread_workspaces.py`](../threads/thread_workspaces.py.md)
- [`src/lib/threads/workspace_follow_ups.py`](../threads/workspace_follow_ups.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FactoryCallError`](#interface-FactoryCallError) | class | ×8 | ×13 | The factory refused an action or gave no answer. | `src/lib/factory_client/factory_cli.py:29-39` |
| [`FactoryCliMissing`](#interface-FactoryCliMissing) | class | ×7 | ×9 | No factory CLI could be started. | `src/lib/factory_client/factory_cli.py:25-26` |
| [`factory_call`](#interface-factory_call) | function | ×3 | ×5 | The result of the factory's *action*, None when it answers nothing; *origin* is the Pi session it runs for. | `src/lib/factory_client/factory_cli.py:42-50` |
| [`factory_actions`](#interface-factory_actions) | function | ×2 | ×2 | Each action by name: its summary, the JSON schema of its params and whether it changes anything. | `src/lib/factory_client/factory_cli.py:96-101` |
| [`validated`](#interface-validated) | function | ×1 | ×1 | The factory's *answer* as *model*. | `src/lib/factory_client/factory_cli.py:53-58` |
| [`FACTORY_CALL_TIMEOUT_SECONDS`](#interface-FACTORY_CALL_TIMEOUT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/factory_client/factory_cli.py:22` |
| [`FACTORY_ERROR_CODES`](#interface-FACTORY_ERROR_CODES) | constant | ×0 | ×0 |  | `src/lib/factory_client/factory_cli.py:20` |
| [`FACTORY_SOURCE`](#interface-FACTORY_SOURCE) | constant | ×0 | ×0 |  | `src/lib/factory_client/factory_cli.py:17` |
| [`FactoryErrorCode`](#interface-FactoryErrorCode) | constant | ×0 | ×0 |  | `src/lib/factory_client/factory_cli.py:19` |
| [`SHARED_READS`](#interface-SHARED_READS) | constant | ×0 | ×0 |  | `src/lib/factory_client/factory_cli.py:62` |
| [`factory_read`](#interface-factory_read) | function | ×0 | ×0 | `factory_call` in which equal calls of `SHARED_READS` at one time share a CLI run. | `src/lib/factory_client/factory_cli.py:67-78` |

<a id="interface-FactoryCallError"></a>

**`FactoryCallError`** · `src/lib/factory_client/factory_cli.py:29-39` · class · ×8 files · ×13 uses

```python
class FactoryCallError(RuntimeError)
```

The factory refused an action or gave no answer.

`detail` is the core's hint, if any: `{"force": true}` when the parameter `force` would allow a refused removal.

<a id="interface-FactoryCliMissing"></a>

**`FactoryCliMissing`** · `src/lib/factory_client/factory_cli.py:25-26` · class · ×7 files · ×9 uses

```python
class FactoryCliMissing(RuntimeError)
```

No factory CLI could be started.

<a id="interface-factory_call"></a>

**`factory_call`** · `src/lib/factory_client/factory_cli.py:42-50` · function · ×3 files · ×5 uses

```python
async def factory_call(action: str, params: dict[str, Any], origin: str | None = None) -> Any
```

The result of the factory's *action*, None when it answers nothing; *origin* is the Pi session it runs for.

<a id="interface-factory_actions"></a>

**`factory_actions`** · `src/lib/factory_client/factory_cli.py:96-101` · function · ×2 files · ×2 uses

```python
async def factory_actions() -> dict[str, Any]
```

Each action by name: its summary, the JSON schema of its params and whether it changes anything.

<a id="interface-validated"></a>

**`validated`** · `src/lib/factory_client/factory_cli.py:53-58` · function · ×1 files · ×1 uses

```python
def validated[Answer: BaseModel](model: type[Answer], answer: object) -> Answer
```

The factory's *answer* as *model*.

<a id="interface-FACTORY_CALL_TIMEOUT_SECONDS"></a>

**`FACTORY_CALL_TIMEOUT_SECONDS`** · `src/lib/factory_client/factory_cli.py:22` · constant · ×0 files · ×0 uses

```python
FACTORY_CALL_TIMEOUT_SECONDS
```

<a id="interface-FACTORY_ERROR_CODES"></a>

**`FACTORY_ERROR_CODES`** · `src/lib/factory_client/factory_cli.py:20` · constant · ×0 files · ×0 uses

```python
FACTORY_ERROR_CODES: tuple[FactoryErrorCode, ...]
```

<a id="interface-FACTORY_SOURCE"></a>

**`FACTORY_SOURCE`** · `src/lib/factory_client/factory_cli.py:17` · constant · ×0 files · ×0 uses

```python
FACTORY_SOURCE
```

<a id="interface-FactoryErrorCode"></a>

**`FactoryErrorCode`** · `src/lib/factory_client/factory_cli.py:19` · constant · ×0 files · ×0 uses

```python
FactoryErrorCode
```

<a id="interface-SHARED_READS"></a>

**`SHARED_READS`** · `src/lib/factory_client/factory_cli.py:62` · constant · ×0 files · ×0 uses

```python
SHARED_READS
```

<a id="interface-factory_read"></a>

**`factory_read`** · `src/lib/factory_client/factory_cli.py:67-78` · function · ×0 files · ×0 uses

```python
async def factory_read(action: str, params: dict[str, Any], origin: str | None = None) -> Any
```

`factory_call` in which equal calls of `SHARED_READS` at one time share a CLI run.
