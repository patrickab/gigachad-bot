# `src/lib/assistant/agent_sandbox_adapter.py`

Lets async backend code run commands and scripts in the blocking native sandbox.

The sandbox library is synchronous, so calling it directly would block the server's event loop. This adapter runs each call in a worker thread and defines the interface through which the sandbox service runs things; the types of invocations and results stay the library's own.

Consumes:
- The `agent_sandbox` package's `Sandbox`, whose run and script calls block

Provides:
- An awaitable runner interface that other implementations can stand in for
- Script failures as one application error type instead of the sandbox library's own

Invariants:
- One adapter holds one sandbox, meant to live as long as the application

Facts:
- Only script runs translate `AgentSandboxError`; a plain `run` lets it through unchanged

## Directory

- [`src/lib/assistant/`](../assistant.md)

## Imported by

- [`src/backend/routes/deps.py`](../../backend/routes/deps.py.md)
- [`src/backend/routes/tool_server.py`](../../backend/routes/tool_server.py.md)
- [`src/lib/assistant/plots.py`](plots.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SandboxRunner`](#interface-SandboxRunner) | class | ×3 | ×4 |  | `src/lib/assistant/agent_sandbox_adapter.py:15-16` |
| [`AgentSandboxRunnerAdapter`](#interface-AgentSandboxRunnerAdapter) | class | ×1 | ×1 | Bridge one application-lifetime native sandbox into asyncio. | `src/lib/assistant/agent_sandbox_adapter.py:19-32` |
| [`SandboxScriptError`](#interface-SandboxScriptError) | class | ×1 | ×1 | Report disposable script failures without runtime detail. | `src/lib/assistant/agent_sandbox_adapter.py:11-12` |

<a id="interface-SandboxRunner"></a>

**`SandboxRunner`** · `src/lib/assistant/agent_sandbox_adapter.py:15-16` · class · ×3 files · ×4 uses

```python
class SandboxRunner(Protocol)
```

<a id="interface-AgentSandboxRunnerAdapter"></a>

**`AgentSandboxRunnerAdapter`** · `src/lib/assistant/agent_sandbox_adapter.py:19-32` · class · ×1 files · ×1 uses

```python
class AgentSandboxRunnerAdapter
```

Bridge one application-lifetime native sandbox into asyncio.

<a id="interface-SandboxScriptError"></a>

**`SandboxScriptError`** · `src/lib/assistant/agent_sandbox_adapter.py:11-12` · class · ×1 files · ×1 uses

```python
class SandboxScriptError(RuntimeError)
```

Report disposable script failures without runtime detail.
