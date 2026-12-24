# `src/lib/sandbox_plot.py`

Draws interactive charts for a chat by letting a model write a plot script and running it in a sandbox.

The fast path asks the chat model for one throwaway script and repairs it once if it fails. When that yields no figure, an agent in the chat's persistent sandbox workspace draws the chart instead.

Consumes:
- The chat model, given the user's message, history and images
- The sandbox service, for one script or a workspace agent run
- The sandbox-plot dependency group of pyproject.toml, named in the prompts

Provides:
- A tool result with the figure and its script for the browser, and a short brief for the model's answer

Invariants:
- A fast script must print only the figure JSON with a list of traces; the workspace agent must write plot.json

Facts:
- The dependency group is read at import, so removing or renaming it breaks loading this module
- Any failure of the fast path is logged and leads to the workspace agent, never to the user
- The answering model sees the script, not the chart; without a script it only gets the trace count
- The workspace agent keeps its own sandbox scope, so later requests in a chat that reach it revise the same plot file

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
