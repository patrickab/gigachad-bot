# `src/lib/sandbox_plot.py`

Create interactive Plotly figures through the fast or persistent sandbox path.

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/agent_sandbox_adapter.py`](agent_sandbox_adapter.py.md)
- [`src/lib/completions.py`](completions.py.md)
- [`src/lib/sandbox_service.py`](sandbox_service.py.md)
- [`src/lib/tool_context.py`](tool_context.py.md)
- [`src/lib/toolcalling.py`](toolcalling.py.md)

## Imported by

- [`src/lib/tools.py`](tools.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`create_sandbox_plot`](#interface-create_sandbox_plot) | function | ×1 | ×1 | Create a Plotly figure, then hand the answer round the code that drew it. | `src/lib/sandbox_plot.py:196-231` |
| [`PLOTLY_MEDIA_TYPE`](sandbox_service.py.md#interface-PLOTLY_MEDIA_TYPE) | re-export | ×0 | ×0 | from src/lib/sandbox_service.py | `src/lib/sandbox_plot.py:16` |
| [`logger`](#interface-logger) | constant | ×0 | ×0 |  | `src/lib/sandbox_plot.py:22` |
| [`sandbox_plot_dependencies`](#interface-sandbox_plot_dependencies) | function | ×0 | ×0 | Read the packages of the sandbox-plot dependency group. | `src/lib/sandbox_plot.py:25-32` |

<a id="interface-create_sandbox_plot"></a>

**`create_sandbox_plot`** · `src/lib/sandbox_plot.py:196-231` · function · ×1 files · ×1 uses

```python
async def create_sandbox_plot(context: ToolContext, sandbox: SandboxService) -> ToolOutcome
```

Create a Plotly figure, then hand the answer round the code that drew it.

<a id="interface-PLOTLY_MEDIA_TYPE"></a>

**`PLOTLY_MEDIA_TYPE`** · `src/lib/sandbox_plot.py:16` · re-export · ×0 files · ×0 uses

Defined in [`src/lib/sandbox_service.py`](sandbox_service.py.md#interface-PLOTLY_MEDIA_TYPE)

<a id="interface-logger"></a>

**`logger`** · `src/lib/sandbox_plot.py:22` · constant · ×0 files · ×0 uses

```python
logger
```

<a id="interface-sandbox_plot_dependencies"></a>

**`sandbox_plot_dependencies`** · `src/lib/sandbox_plot.py:25-32` · function · ×0 files · ×0 uses

```python
def sandbox_plot_dependencies() -> str
```

Read the packages of the sandbox-plot dependency group.
