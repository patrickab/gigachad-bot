# `src/lib/factory_client/factory_cli.py`

Runs the agent factory's actions for the backend, one `factory` command process per call.

A release of the factory takes effect on the next call without a backend restart. Equal calls of a few reads share one run.

Consumes:
- The `factory` command (`AGENT_FACTORY_CLI`, else on PATH) with JSON on stdin and one JSON document as answer
- The performance recorder, for the duration of each command run

Provides:
- An action's result, or the factory's refusal as an exception with its code
- A `child.factory` performance record per command run, named by the action alone

Facts:
- Every call pays the command's process start
- Only `waves.list`, `tasks.list`, `brainstorm.get` and `brainstorm.details` are coalesced; workspace calls are not
- A run the command ends with a refusal is recorded with outcome `ok`: only a timeout, a failed start or a cancellation changes it

## Directory

- [`src/lib/factory_client/`](../factory_client.md)

## Imports

- [`src/lib/foundation/perf.py`](../foundation/perf.py.md)
- [`src/lib/foundation/process_owner.py`](../foundation/process_owner.py.md)
- [`src/lib/foundation/upstream.py`](../foundation/upstream.py.md)

## Imported by

- [`perf/factory_export.py`](../../../perf/factory_export.py.md)
- [`src/backend/routes/factory.py`](../../backend/routes/factory.py.md)
- [`src/backend/routes/tool_server.py`](../../backend/routes/tool_server.py.md)
- [`src/lib/factory_client/factory_workspaces.py`](factory_workspaces.py.md)
- [`src/lib/factory_client/mounted_repositories.py`](mounted_repositories.py.md)
- [`src/lib/factory_client/plan_starts.py`](plan_starts.py.md)
- [`src/lib/previews/preview_cleanup.py`](../previews/preview_cleanup.py.md)
- [`src/lib/threads/decision_asks.py`](../threads/decision_asks.py.md)
- [`src/lib/threads/spare_threads.py`](../threads/spare_threads.py.md)
- [`src/lib/threads/thread_workspaces.py`](../threads/thread_workspaces.py.md)
- [`src/lib/threads/workspace_follow_ups.py`](../threads/workspace_follow_ups.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FactoryCallError`](#interface-FactoryCallError) | class | ×7 | ×10 | The factory core refused an action: `code` is the core's (`FACTORY_ERROR_CODES`), the message one sentence, `detail`… | `src/lib/factory_client/factory_cli.py:53-61` |
| [`FactoryPluginMissing`](#interface-FactoryPluginMissing) | class | ×6 | ×6 | No factory CLI could be started: the message names the command and where the factory comes from. | `src/lib/factory_client/factory_cli.py:49-50` |
| [`factory_actions`](#interface-factory_actions) | function | ×2 | ×2 | The factory core's `ACTIONS`: each action's summary, JSON schema of its params and whether it changes anything. | `src/lib/factory_client/factory_cli.py:113-118` |
| [`factory_call`](#interface-factory_call) | function | ×2 | ×3 | Run the factory core's *action* with *params*, as the Pi session *origin* when given; its result, None without one. | `src/lib/factory_client/factory_cli.py:64-72` |
| [`FACTORY_CALL_TIMEOUT_SECONDS`](#interface-FACTORY_CALL_TIMEOUT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/factory_client/factory_cli.py:43` |
| [`FACTORY_ERROR_CODES`](#interface-FACTORY_ERROR_CODES) | constant | ×0 | ×0 |  | `src/lib/factory_client/factory_cli.py:41` |
| [`FACTORY_PLUGIN_SOURCE`](#interface-FACTORY_PLUGIN_SOURCE) | constant | ×0 | ×0 |  | `src/lib/factory_client/factory_cli.py:38` |
| [`FactoryErrorCode`](#interface-FactoryErrorCode) | constant | ×0 | ×0 |  | `src/lib/factory_client/factory_cli.py:40` |
| [`SHARED_READS`](#interface-SHARED_READS) | constant | ×0 | ×0 |  | `src/lib/factory_client/factory_cli.py:76` |
| [`STDERR_REFUSAL_LINE`](#interface-STDERR_REFUSAL_LINE) | constant | ×0 | ×0 |  | `src/lib/factory_client/factory_cli.py:46` |
| [`factory_read`](#interface-factory_read) | function | ×0 | ×0 | `factory_call`, sharing the CLI run of equal `SHARED_READS`: at most one runs and one waits per action, params, origin. | `src/lib/factory_client/factory_cli.py:81-94` |

<a id="interface-FactoryCallError"></a>

**`FactoryCallError`** · `src/lib/factory_client/factory_cli.py:53-61` · class · ×7 files · ×10 uses

```python
class FactoryCallError(RuntimeError)
```

The factory core refused an action: `code` is the core's (`FACTORY_ERROR_CODES`), the message one sentence,
`detail` the core's structured hint when it gives one (`{"force": true}`: `force` would allow the refused removal).

<a id="interface-FactoryPluginMissing"></a>

**`FactoryPluginMissing`** · `src/lib/factory_client/factory_cli.py:49-50` · class · ×6 files · ×6 uses

```python
class FactoryPluginMissing(RuntimeError)
```

No factory CLI could be started: the message names the command and where the factory comes from.

<a id="interface-factory_actions"></a>

**`factory_actions`** · `src/lib/factory_client/factory_cli.py:113-118` · function · ×2 files · ×2 uses

```python
async def factory_actions() -> dict[str, Any]
```

The factory core's `ACTIONS`: each action's summary, JSON schema of its params and whether it changes anything.

<a id="interface-factory_call"></a>

**`factory_call`** · `src/lib/factory_client/factory_cli.py:64-72` · function · ×2 files · ×3 uses

```python
async def factory_call(action: str, params: dict[str, Any], origin: str | None = None) -> Any
```

Run the factory core's *action* with *params*, as the Pi session *origin* when given; its result, None without one.

<a id="interface-FACTORY_CALL_TIMEOUT_SECONDS"></a>

**`FACTORY_CALL_TIMEOUT_SECONDS`** · `src/lib/factory_client/factory_cli.py:43` · constant · ×0 files · ×0 uses

```python
FACTORY_CALL_TIMEOUT_SECONDS
```

<a id="interface-FACTORY_ERROR_CODES"></a>

**`FACTORY_ERROR_CODES`** · `src/lib/factory_client/factory_cli.py:41` · constant · ×0 files · ×0 uses

```python
FACTORY_ERROR_CODES: tuple[FactoryErrorCode, ...]
```

<a id="interface-FACTORY_PLUGIN_SOURCE"></a>

**`FACTORY_PLUGIN_SOURCE`** · `src/lib/factory_client/factory_cli.py:38` · constant · ×0 files · ×0 uses

```python
FACTORY_PLUGIN_SOURCE
```

<a id="interface-FactoryErrorCode"></a>

**`FactoryErrorCode`** · `src/lib/factory_client/factory_cli.py:40` · constant · ×0 files · ×0 uses

```python
FactoryErrorCode
```

<a id="interface-SHARED_READS"></a>

**`SHARED_READS`** · `src/lib/factory_client/factory_cli.py:76` · constant · ×0 files · ×0 uses

```python
SHARED_READS
```

<a id="interface-STDERR_REFUSAL_LINE"></a>

**`STDERR_REFUSAL_LINE`** · `src/lib/factory_client/factory_cli.py:46` · constant · ×0 files · ×0 uses

```python
STDERR_REFUSAL_LINE
```

<a id="interface-factory_read"></a>

**`factory_read`** · `src/lib/factory_client/factory_cli.py:81-94` · function · ×0 files · ×0 uses

```python
async def factory_read(action: str, params: dict[str, Any], origin: str | None = None) -> Any
```

`factory_call`, sharing the CLI run of equal `SHARED_READS`: at most one runs and one waits per action, params, origin.

A call during a run never takes that run's answer, which may predate the change the caller asks about: it joins
the one run that starts after it.
