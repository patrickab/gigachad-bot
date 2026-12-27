# `src/lib/assistant/plots.py`

Runs a model-written Python script in a sandbox and returns the Plotly figure it makes.

Consumes:
- The disposable sandbox runner

Provides:
- The figure as JSON, or an error text its author can repair the script from

Facts:
- Too much script output is recognised by the sandbox's error wording (`command output exceeds`)

## Directory

- [`src/lib/assistant/`](../assistant.md)

## Imports

- [`src/lib/assistant/agent_sandbox_adapter.py`](agent_sandbox_adapter.py.md)

## Imported by

- [`src/backend/routes/tool_server.py`](../../backend/routes/tool_server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PlotFailed`](#interface-PlotFailed) | class | ×1 | ×1 | The script failed or printed no figure; the message says why. | `src/lib/assistant/plots.py:87-88` |
| [`draw`](#interface-draw) | function | ×0 | ×0 | The Plotly figure *script* leaves in `fig` or prints as JSON. | `src/lib/assistant/plots.py:91-110` |

<a id="interface-PlotFailed"></a>

**`PlotFailed`** · `src/lib/assistant/plots.py:87-88` · class · ×1 files · ×1 uses

```python
class PlotFailed(Exception)
```

The script failed or printed no figure; the message says why.

<a id="interface-draw"></a>

**`draw`** · `src/lib/assistant/plots.py:91-110` · function · ×0 files · ×0 uses

```python
async def draw(runner: SandboxRunner, script: str) -> dict[str, Any]
```

The Plotly figure *script* leaves in `fig` or prints as JSON.
