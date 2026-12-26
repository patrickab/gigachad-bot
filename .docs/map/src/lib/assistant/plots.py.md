# `src/lib/assistant/plots.py`

Draw a Plotly figure from a Python script an agent wrote, in the disposable sandbox.

## Directory

- [`src/lib/assistant/`](../assistant.md)

## Imports

- [`src/lib/assistant/agent_sandbox_adapter.py`](agent_sandbox_adapter.py.md)
- [`src/lib/assistant/sandbox_service.py`](sandbox_service.py.md)

## Imported by

- [`src/backend/routes/tool_server.py`](../../backend/routes/tool_server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PlotFailed`](#interface-PlotFailed) | class | ×1 | ×1 | The script failed or printed no figure; the message says why. | `src/lib/assistant/plots.py:66-67` |
| [`draw`](#interface-draw) | function | ×0 | ×0 | The Plotly figure *script* prints with `print(fig.to_json())` or leaves in `fig`. | `src/lib/assistant/plots.py:70-83` |

<a id="interface-PlotFailed"></a>

**`PlotFailed`** · `src/lib/assistant/plots.py:66-67` · class · ×1 files · ×1 uses

```python
class PlotFailed(Exception)
```

The script failed or printed no figure; the message says why.

<a id="interface-draw"></a>

**`draw`** · `src/lib/assistant/plots.py:70-83` · function · ×0 files · ×0 uses

```python
async def draw(runner: SandboxRunner, script: str) -> dict[str, Any]
```

The Plotly figure *script* prints with `print(fig.to_json())` or leaves in `fig`.
