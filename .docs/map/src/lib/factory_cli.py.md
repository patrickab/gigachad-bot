# `src/lib/factory_cli.py`

Runs the agent factory's actions for the backend by calling its command line tool.

The agent factory runs coding agents in the background and is a separate package with its own releases. The factory routes and the decision store reach it only through this module, which hands over parameters as JSON and turns refusals into typed errors. Running the installed tool anew each time means a newly promoted factory version is used without a backend restart.

Consumes:
- The factory command, from AGENT_FACTORY_CLI or factory on PATH: actions in its --call mode, with JSON on stdin and one JSON document holding result or error on stdout; the catalogue through actions --json
- Refusals as an error document on stdout, else as the stderr line factory: code: message
- The user program environment of `lib.process_owner`, which keeps the backend's database access and virtualenv out: a runner an action starts inherits it in turn

Provides:
- The factory's result unwrapped and otherwise untouched, None for an action without one, or a refusal with the factory's own code and detail
- A distinct error when no factory command can be started
- Shared reads: equal calls of the three lists every open page reloads that arrive while one of them runs share the one process that starts after it

Invariants:
- A shared read never joins a run already under way, whose answer may predate the change asked about; it joins the next one
- A refusal's unknown error code is not replaced by a known one: it becomes a 500 upstream failure. The module itself raises `invalid` for an empty origin, and `failed` for a timeout or a run without a factory answer

State:
- Running and waiting shared reads in memory per process, at most one of each per action, parameters and origin

Facts:
- Actions must run in --call mode: --json drops a refusal's detail, without which the board cannot offer to delete a task with unmerged work anyway
- The calling session is passed as the environment variable PI_SESSION_ID, never as a parameter
- The timeout is 900 seconds because starting a task runs worktree hooks before it answers
- A timeout kills only the command itself, not what it started
- A backend restart loses a call in flight, while a runner already started lives on
- A caller that disconnects does not cancel a shared read for the others

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/process_owner.py`](process_owner.py.md)
- [`src/lib/upstream.py`](upstream.py.md)

## Imported by

- [`src/backend/routes/factory.py`](../backend/routes/factory.py.md)
- [`src/backend/routes/tool_server.py`](../backend/routes/tool_server.py.md)
- [`src/lib/decision_asks.py`](decision_asks.py.md)
- [`src/lib/factory_workspaces.py`](factory_workspaces.py.md)
- [`src/lib/plan_starts.py`](plan_starts.py.md)
- [`src/lib/preview_cleanup.py`](preview_cleanup.py.md)
- [`src/lib/thread_workspaces.py`](thread_workspaces.py.md)
- [`src/lib/workspace_follow_ups.py`](workspace_follow_ups.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FactoryCallError`](#interface-FactoryCallError) | class | ×4 | ×6 | The factory core refused an action: `code` is the core's (`FACTORY_ERROR_CODES`), the message one sentence, `detail`… | `src/lib/factory_cli.py:51-59` |
| [`FactoryPluginMissing`](#interface-FactoryPluginMissing) | class | ×3 | ×3 | No factory CLI could be started: the message names the command and where the factory comes from. | `src/lib/factory_cli.py:47-48` |
| [`FACTORY_CALL_TIMEOUT_SECONDS`](#interface-FACTORY_CALL_TIMEOUT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/factory_cli.py:41` |
| [`FACTORY_ERROR_CODES`](#interface-FACTORY_ERROR_CODES) | constant | ×0 | ×0 |  | `src/lib/factory_cli.py:39` |
| [`FACTORY_PLUGIN_SOURCE`](#interface-FACTORY_PLUGIN_SOURCE) | constant | ×0 | ×0 |  | `src/lib/factory_cli.py:36` |
| [`FactoryErrorCode`](#interface-FactoryErrorCode) | constant | ×0 | ×0 |  | `src/lib/factory_cli.py:38` |
| [`SHARED_READS`](#interface-SHARED_READS) | constant | ×0 | ×0 |  | `src/lib/factory_cli.py:74` |
| [`STDERR_REFUSAL_LINE`](#interface-STDERR_REFUSAL_LINE) | constant | ×0 | ×0 |  | `src/lib/factory_cli.py:44` |
| [`factory_actions`](#interface-factory_actions) | function | ×0 | ×0 | The factory core's `ACTIONS`: each action's summary, JSON schema of its params and whether it changes anything. | `src/lib/factory_cli.py:111-116` |
| [`factory_call`](#interface-factory_call) | function | ×0 | ×0 | Run the factory core's *action* with *params*, as the Pi session *origin* when given; its result, None without one. | `src/lib/factory_cli.py:62-70` |
| [`factory_read`](#interface-factory_read) | function | ×0 | ×0 | `factory_call`, sharing the CLI run of equal `SHARED_READS`: at most one runs and one waits per action, params, origin. | `src/lib/factory_cli.py:79-92` |

<a id="interface-FactoryCallError"></a>

**`FactoryCallError`** · `src/lib/factory_cli.py:51-59` · class · ×4 files · ×6 uses

```python
class FactoryCallError(RuntimeError)
```

The factory core refused an action: `code` is the core's (`FACTORY_ERROR_CODES`), the message one sentence,
`detail` the core's structured hint when it gives one (`{"force": true}`: `force` would allow the refused removal).

<a id="interface-FactoryPluginMissing"></a>

**`FactoryPluginMissing`** · `src/lib/factory_cli.py:47-48` · class · ×3 files · ×3 uses

```python
class FactoryPluginMissing(RuntimeError)
```

No factory CLI could be started: the message names the command and where the factory comes from.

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

**`SHARED_READS`** · `src/lib/factory_cli.py:74` · constant · ×0 files · ×0 uses

```python
SHARED_READS
```

<a id="interface-STDERR_REFUSAL_LINE"></a>

**`STDERR_REFUSAL_LINE`** · `src/lib/factory_cli.py:44` · constant · ×0 files · ×0 uses

```python
STDERR_REFUSAL_LINE
```

<a id="interface-factory_actions"></a>

**`factory_actions`** · `src/lib/factory_cli.py:111-116` · function · ×0 files · ×0 uses

```python
async def factory_actions() -> dict[str, Any]
```

The factory core's `ACTIONS`: each action's summary, JSON schema of its params and whether it changes anything.

<a id="interface-factory_call"></a>

**`factory_call`** · `src/lib/factory_cli.py:62-70` · function · ×0 files · ×0 uses

```python
async def factory_call(action: str, params: dict[str, Any], origin: str | None = None) -> Any
```

Run the factory core's *action* with *params*, as the Pi session *origin* when given; its result, None without one.

<a id="interface-factory_read"></a>

**`factory_read`** · `src/lib/factory_cli.py:79-92` · function · ×0 files · ×0 uses

```python
async def factory_read(action: str, params: dict[str, Any], origin: str | None = None) -> Any
```

`factory_call`, sharing the CLI run of equal `SHARED_READS`: at most one runs and one waits per action, params, origin.

A call during a run never takes that run's answer, which may predate the change the caller asks about: it joins
the one run that starts after it.
