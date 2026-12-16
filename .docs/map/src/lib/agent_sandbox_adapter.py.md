# `src/lib/agent_sandbox_adapter.py`

Adapt native sandbox calls to Gigachad's asynchronous runner seam.

## Directory

- [`src/lib/`](../lib.md)

## Imported by

- [`src/backend/routes/deps.py`](../backend/routes/deps.py.md)
- [`src/lib/sandbox_plot.py`](sandbox_plot.py.md)
- [`src/lib/sandbox_service.py`](sandbox_service.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SandboxRunner`](#interface-SandboxRunner) | class | ×2 | ×3 |  | `src/lib/agent_sandbox_adapter.py:15-18` |
| [`AgentSandboxRunnerAdapter`](#interface-AgentSandboxRunnerAdapter) | class | ×1 | ×1 | Bridge one application-lifetime native sandbox into asyncio. | `src/lib/agent_sandbox_adapter.py:21-37` |
| [`SandboxScriptError`](#interface-SandboxScriptError) | class | ×1 | ×1 | Report disposable script failures without runtime detail. | `src/lib/agent_sandbox_adapter.py:11-12` |

<a id="interface-SandboxRunner"></a>

**`SandboxRunner`** · `src/lib/agent_sandbox_adapter.py:15-18` · class · ×2 files · ×3 uses

```python
class SandboxRunner(Protocol)
```

<a id="interface-AgentSandboxRunnerAdapter"></a>

**`AgentSandboxRunnerAdapter`** · `src/lib/agent_sandbox_adapter.py:21-37` · class · ×1 files · ×1 uses

```python
class AgentSandboxRunnerAdapter
```

Bridge one application-lifetime native sandbox into asyncio.

<a id="interface-SandboxScriptError"></a>

**`SandboxScriptError`** · `src/lib/agent_sandbox_adapter.py:11-12` · class · ×1 files · ×1 uses

```python
class SandboxScriptError(RuntimeError)
```

Report disposable script failures without runtime detail.
