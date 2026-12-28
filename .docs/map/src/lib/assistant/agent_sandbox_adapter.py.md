# `src/lib/assistant/agent_sandbox_adapter.py`

Lets async backend code run Python scripts in the blocking native sandbox.

The `agent_sandbox` library is synchronous, so calling it directly would block the server's event loop. This adapter runs each script in a worker thread of its own pool and defines the runner interface the backend depends on.

Consumes:
- The `agent_sandbox` package's `Sandbox`, whose script call blocks

Provides:
- An awaitable runner interface that other implementations can stand in for
- At most `_MAX_PARALLEL_SCRIPTS` scripts side by side; further ones wait for one to end
- Sandbox failures as one application error type, `SandboxScriptError`

Invariants:
- One adapter holds one sandbox and one thread pool, meant to live as long as the application

Facts:
- Scripts do not run in asyncio's default executor: each holds its thread until it ends and would keep short calls waiting
- The timeout is handed to the sandbox call, so it does not bound the wait for a free thread

## Directory

- [`src/lib/assistant/`](../assistant.md)

## Imported by

- [`src/backend/routes/deps.py`](../../backend/routes/deps.py.md)
- [`src/backend/routes/tool_server.py`](../../backend/routes/tool_server.py.md)
- [`src/lib/assistant/plots.py`](plots.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SandboxRunner`](#interface-SandboxRunner) | class | ×3 | ×4 |  | `src/lib/assistant/agent_sandbox_adapter.py:19-20` |
| [`AgentSandboxRunnerAdapter`](#interface-AgentSandboxRunnerAdapter) | class | ×1 | ×1 | Runs scripts side by side, those beyond `_MAX_PARALLEL_SCRIPTS` once an earlier one ends. | `src/lib/assistant/agent_sandbox_adapter.py:23-37` |
| [`SandboxScriptError`](#interface-SandboxScriptError) | class | ×1 | ×1 | A script failed; the message says why. | `src/lib/assistant/agent_sandbox_adapter.py:15-16` |

<a id="interface-SandboxRunner"></a>

**`SandboxRunner`** · `src/lib/assistant/agent_sandbox_adapter.py:19-20` · class · ×3 files · ×4 uses

```python
class SandboxRunner(Protocol)
```

<a id="interface-AgentSandboxRunnerAdapter"></a>

**`AgentSandboxRunnerAdapter`** · `src/lib/assistant/agent_sandbox_adapter.py:23-37` · class · ×1 files · ×1 uses

```python
class AgentSandboxRunnerAdapter
```

Runs scripts side by side, those beyond `_MAX_PARALLEL_SCRIPTS` once an earlier one ends.

<a id="interface-SandboxScriptError"></a>

**`SandboxScriptError`** · `src/lib/assistant/agent_sandbox_adapter.py:15-16` · class · ×1 files · ×1 uses

```python
class SandboxScriptError(RuntimeError)
```

A script failed; the message says why.
