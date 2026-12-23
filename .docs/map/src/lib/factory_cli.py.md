# `src/lib/factory_cli.py`

Runs agent-factory's factory CLI actions for the backend; keeps no factory state.

Factory settings, models and roles are owned by the factory core (settings.get|set), not by the gigachad database or this module.

Consumes:
- factory CLI (AGENT_FACTORY_CLI or PATH)

Provides:
- factory_call, factory_actions
- factory_read: factory_call that shares one CLI run between equal calls of the list actions in SHARED_READS

Invariants:
- BACKEND_ONLY_ENV (database credentials, GIGACHAD_ENV, the session owner login and similar) is stripped from the CLI's environment, so a runner never reaches the backend's database
- A shared read never answers from a run that started before the call: it joins the one run that starts next, so a caller sees the change it asks about
- Only actions that change nothing belong in SHARED_READS

State:
- The running and the waiting shared read per action, params and origin, in process memory only while they last

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/upstream.py`](upstream.py.md)

## Imported by

- [`src/backend/routes/factory.py`](../backend/routes/factory.py.md)
- [`src/backend/routes/tool_server.py`](../backend/routes/tool_server.py.md)
- [`src/lib/decision_asks.py`](decision_asks.py.md)
- [`src/lib/preview_cleanup.py`](preview_cleanup.py.md)
- [`src/lib/thread_shell.py`](thread_shell.py.md)
- [`src/lib/thread_workspaces.py`](thread_workspaces.py.md)
- [`src/lib/workspace_follow_ups.py`](workspace_follow_ups.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FactoryCallError`](#interface-FactoryCallError) | class | ×2 | ×2 | The factory core refused an action: `code` is the core's (`FACTORY_ERROR_CODES`), the message one sentence, `detail`… | `src/lib/factory_cli.py:70-78` |
| [`FactoryPluginMissing`](#interface-FactoryPluginMissing) | class | ×2 | ×2 | No factory CLI could be started: the message names the command and where the factory comes from. | `src/lib/factory_cli.py:66-67` |
| [`_cli_environment`](#interface-_cli_environment) | function | ×1 | ×1 | The backend's environment without what only the backend has, plus *extra_env*. | `src/lib/factory_cli.py:149-154` |
| [`BACKEND_ONLY_ENV`](#interface-BACKEND_ONLY_ENV) | constant | ×0 | ×0 |  | `src/lib/factory_cli.py:45-60` |
| [`FACTORY_CALL_TIMEOUT_SECONDS`](#interface-FACTORY_CALL_TIMEOUT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/factory_cli.py:41` |
| [`FACTORY_ERROR_CODES`](#interface-FACTORY_ERROR_CODES) | constant | ×0 | ×0 |  | `src/lib/factory_cli.py:39` |
| [`FACTORY_PLUGIN_SOURCE`](#interface-FACTORY_PLUGIN_SOURCE) | constant | ×0 | ×0 |  | `src/lib/factory_cli.py:36` |
| [`FactoryErrorCode`](#interface-FactoryErrorCode) | constant | ×0 | ×0 |  | `src/lib/factory_cli.py:38` |
| [`SHARED_READS`](#interface-SHARED_READS) | constant | ×0 | ×0 |  | `src/lib/factory_cli.py:90` |
| [`STDERR_REFUSAL_LINE`](#interface-STDERR_REFUSAL_LINE) | constant | ×0 | ×0 |  | `src/lib/factory_cli.py:63` |
| [`factory_actions`](#interface-factory_actions) | function | ×0 | ×0 | The factory core's `ACTIONS`: each action's summary, JSON schema of its params and whether it changes anything. | `src/lib/factory_cli.py:127-132` |
| [`factory_call`](#interface-factory_call) | function | ×0 | ×0 | Run the factory core's *action* with *params*, as the Pi session *origin* when given; its result as plain JSON. | `src/lib/factory_cli.py:81-86` |
| [`factory_read`](#interface-factory_read) | function | ×0 | ×0 | `factory_call`, sharing the CLI run of equal `SHARED_READS`: at most one runs and one waits per action, params, origin. | `src/lib/factory_cli.py:95-108` |

<a id="interface-FactoryCallError"></a>

**`FactoryCallError`** · `src/lib/factory_cli.py:70-78` · class · ×2 files · ×2 uses

```python
class FactoryCallError(RuntimeError)
```

The factory core refused an action: `code` is the core's (`FACTORY_ERROR_CODES`), the message one sentence,
`detail` the core's structured hint when it gives one (`{"force": true}`: `force` would allow the refused removal).

<a id="interface-FactoryPluginMissing"></a>

**`FactoryPluginMissing`** · `src/lib/factory_cli.py:66-67` · class · ×2 files · ×2 uses

```python
class FactoryPluginMissing(RuntimeError)
```

No factory CLI could be started: the message names the command and where the factory comes from.

<a id="interface-_cli_environment"></a>

**`_cli_environment`** · `src/lib/factory_cli.py:149-154` · function · ×1 files · ×1 uses

```python
def _cli_environment(extra_env: dict[str, str]) -> dict[str, str]
```

The backend's environment without what only the backend has, plus *extra_env*.

<a id="interface-BACKEND_ONLY_ENV"></a>

**`BACKEND_ONLY_ENV`** · `src/lib/factory_cli.py:45-60` · constant · ×0 files · ×0 uses

```python
BACKEND_ONLY_ENV
```

<a id="interface-FACTORY_CALL_TIMEOUT_SECONDS"></a>

**`FACTORY_CALL_TIMEOUT_SECONDS`** · `src/lib/factory_cli.py:41` · constant · ×0 files · ×0 uses

```python
FACTORY_CALL_TIMEOUT_SECONDS
```

<a id="interface-FACTORY_ERROR_CODES"></a>

**`FACTORY_ERROR_CODES`** · `src/lib/factory_cli.py:39` · constant · ×0 files · ×0 uses

```python
FACTORY_ERROR_CODES: tuple[FactoryErrorCode, ...]
```

<a id="interface-FACTORY_PLUGIN_SOURCE"></a>

**`FACTORY_PLUGIN_SOURCE`** · `src/lib/factory_cli.py:36` · constant · ×0 files · ×0 uses

```python
FACTORY_PLUGIN_SOURCE
```

<a id="interface-FactoryErrorCode"></a>

**`FactoryErrorCode`** · `src/lib/factory_cli.py:38` · constant · ×0 files · ×0 uses

```python
FactoryErrorCode
```

<a id="interface-SHARED_READS"></a>

**`SHARED_READS`** · `src/lib/factory_cli.py:90` · constant · ×0 files · ×0 uses

```python
SHARED_READS
```

<a id="interface-STDERR_REFUSAL_LINE"></a>

**`STDERR_REFUSAL_LINE`** · `src/lib/factory_cli.py:63` · constant · ×0 files · ×0 uses

```python
STDERR_REFUSAL_LINE
```

<a id="interface-factory_actions"></a>

**`factory_actions`** · `src/lib/factory_cli.py:127-132` · function · ×0 files · ×0 uses

```python
async def factory_actions() -> dict[str, Any]
```

The factory core's `ACTIONS`: each action's summary, JSON schema of its params and whether it changes anything.

<a id="interface-factory_call"></a>

**`factory_call`** · `src/lib/factory_cli.py:81-86` · function · ×0 files · ×0 uses

```python
async def factory_call(action: str, params: dict[str, Any], origin: str | None = None) -> Any
```

Run the factory core's *action* with *params*, as the Pi session *origin* when given; its result as plain JSON.

<a id="interface-factory_read"></a>

**`factory_read`** · `src/lib/factory_cli.py:95-108` · function · ×0 files · ×0 uses

```python
async def factory_read(action: str, params: dict[str, Any], origin: str | None = None) -> Any
```

`factory_call`, sharing the CLI run of equal `SHARED_READS`: at most one runs and one waits per action, params, origin.

A call during a run never takes that run's answer, which may predate the change the caller asks about: it joins
the one run that starts after it.
