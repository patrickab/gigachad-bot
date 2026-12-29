# `src/lib/assistant`

Gives the plain chat its tools and skills, and draws the plots that chats and agent threads show.

A plain chat is a conversation with a language model, as opposed to an agent thread, which runs in the agent engine. Its tools are gigachad's agent tools: `chat_tools.py` lists and calls them over genai-host's chat route, and `toolcalling.py` offers them to the model, runs the calls it makes, up to a fixed number per answer, and lets it answer in text. `plots.py` runs a model-written script in a disposable sandbox to get a Plotly figure and `plot_image.py` draws a figure or a diagram as a still image or PDF, both also for the agent threads' routes. `sandbox_files.py` stores a chat's plot files, and `chat_cleanup.py` releases what deleted chats leave behind.

## Parent

- [`src/lib/`](../lib.md)

## Contents

| Name                                                                | Description |
| ------------------------------------------------------------------- | --- |
| [`__init__.py`](assistant/__init__.py.md)                           | Empty file that marks the assistant folder as a Python package. |
| [`agent_sandbox_adapter.py`](assistant/agent_sandbox_adapter.py.md) | Lets async backend code run Python scripts in the blocking native sandbox. |
| [`chat_cleanup.py`](assistant/chat_cleanup.py.md)                   | Cleans up after deleted chats: their uploads, derived data and sandbox files. |
| [`chat_skills.py`](assistant/chat_skills.py.md)                     | Defines the `$name` skills of the plain chat and recognises a message that calls one. |
| [`chat_tools.py`](assistant/chat_tools.py.md)                       | Offers the plain chat gigachad's tools for one turn and adds source citations and plot handling. |
| [`image_paths.py`](assistant/image_paths.py.md)                     | Loads the images a user uploaded to a chat so they can be sent along with a prompt. |
| [`non_user_prompts.py`](assistant/non_user_prompts.py.md)           | Holds the system prompt that makes a model transcribe an image into Markdown. |
| [`plot_image.py`](assistant/plot_image.py.md)                       | Turns a Plotly figure or a drawn diagram into a still PNG or PDF with a headless Chrome. |
| [`plots.py`](assistant/plots.py.md)                                 | Runs a model-written Python script in a sandbox and returns the Plotly figure it makes. |
| [`pyproject.toml`](assistant/pyproject.toml.md)                     | Declares the assistant library as a package of the Python workspace, with what it depends on. |
| [`sandbox_files.py`](assistant/sandbox_files.py.md)                 | Stores the figures and draft images of a chat's plots and deletes those no chat uses any more. |
| [`toolcalling.py`](assistant/toolcalling.py.md)                     | Runs a chat turn in which the model may call tools, gets their results and finally answers in text. |

## Imports from

- [`src/lib/content/`](content.md)
- [`src/lib/foundation/`](foundation.md)
- [`src/lib/model_access/`](model_access.md)
- [`src/lib/storage/`](storage.md)

## Imported by

- [`src/backend/routes/`](../backend/routes.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ChatCleanup`](assistant/chat_cleanup.py.md#interface-ChatCleanup) | class | ×3 | ×6 |  | `src/lib/assistant/chat_cleanup.py:13-31` |
| [`SandboxFiles`](assistant/sandbox_files.py.md#interface-SandboxFiles) | class | ×2 | ×4 |  | `src/lib/assistant/sandbox_files.py:22-65` |
| [`SandboxRunner`](assistant/agent_sandbox_adapter.py.md#interface-SandboxRunner) | class | ×2 | ×3 |  | `src/lib/assistant/agent_sandbox_adapter.py:19-20` |
| [`AgentSandboxRunnerAdapter`](assistant/agent_sandbox_adapter.py.md#interface-AgentSandboxRunnerAdapter) | class | ×1 | ×1 | Runs scripts side by side, those beyond `_MAX_PARALLEL_SCRIPTS` once an earlier one ends. | `src/lib/assistant/agent_sandbox_adapter.py:23-37` |
| [`CHAT_SKILLS`](assistant/chat_skills.py.md#interface-CHAT_SKILLS) | constant | ×1 | ×1 |  | `src/lib/assistant/chat_skills.py:24-32` |
| [`ChatTools`](assistant/chat_tools.py.md#interface-ChatTools) | class | ×1 | ×1 | Runs the tool calls of one turn. | `src/lib/assistant/chat_tools.py:120-224` |
| [`FigureNotDrawable`](assistant/plot_image.py.md#interface-FigureNotDrawable) | class | ×1 | ×1 | Plotly itself fails on the figure, so the user would see no plot either. The message is for the script's author. | `src/lib/assistant/plot_image.py:78-79` |
| [`PLOTLY_MEDIA_TYPE`](assistant/sandbox_files.py.md#interface-PLOTLY_MEDIA_TYPE) | constant | ×1 | ×1 |  | `src/lib/assistant/sandbox_files.py:17` |
| [`PlotFailed`](assistant/plots.py.md#interface-PlotFailed) | class | ×1 | ×1 | The script failed or left no figure. The message tells its author why. | `src/lib/assistant/plots.py:102-103` |
| [`PlotImageFailed`](assistant/plot_image.py.md#interface-PlotImageFailed) | class | ×1 | ×1 | The image could not be drawn. The message says why. | `src/lib/assistant/plot_image.py:74-75` |
| [`SYS_OCR_TEXT_EXTRACTION`](assistant/non_user_prompts.py.md#interface-SYS_OCR_TEXT_EXTRACTION) | constant | ×1 | ×1 |  | `src/lib/assistant/non_user_prompts.py:4-24` |
| [`ToolOptions`](assistant/chat_tools.py.md#interface-ToolOptions) | class | ×1 | ×2 |  | `src/lib/assistant/chat_tools.py:67-69` |
| [`called_skill`](assistant/chat_skills.py.md#interface-called_skill) | function | ×1 | ×1 | The skill the typed text of *message* opens with and what it asks of it, attached files included. None when it calls… | `src/lib/assistant/chat_skills.py:44-53` |
| [`offered_tools`](assistant/chat_tools.py.md#interface-offered_tools) | function | ×1 | ×1 | Every tool a chat may call, fewer without host access. | `src/lib/assistant/chat_tools.py:95-101` |
| [`resolve_chat_image_paths`](assistant/image_paths.py.md#interface-resolve_chat_image_paths) | function | ×1 | ×1 | The uploads *images* name, each once. Missing ones and names of anything but a chat upload are skipped. | `src/lib/assistant/image_paths.py:52-69` |
| [`stream_chat_with_tools`](assistant/chat_tools.py.md#interface-stream_chat_with_tools) | function | ×1 | ×1 | Stream the events of a turn that may call the *enabled* tools. | `src/lib/assistant/chat_tools.py:227-241` |

**`ChatCleanup`** · `src/lib/assistant/chat_cleanup.py:13-31` · class · ×3 files · ×6 uses

```python
class ChatCleanup
```

**`SandboxFiles`** · `src/lib/assistant/sandbox_files.py:22-65` · class · ×2 files · ×4 uses

```python
class SandboxFiles
```

**`SandboxRunner`** · `src/lib/assistant/agent_sandbox_adapter.py:19-20` · class · ×2 files · ×3 uses

```python
class SandboxRunner(Protocol)
```

**`AgentSandboxRunnerAdapter`** · `src/lib/assistant/agent_sandbox_adapter.py:23-37` · class · ×1 files · ×1 uses

```python
class AgentSandboxRunnerAdapter
```

Runs scripts side by side, those beyond `_MAX_PARALLEL_SCRIPTS` once an earlier one ends.

**`CHAT_SKILLS`** · `src/lib/assistant/chat_skills.py:24-32` · constant · ×1 files · ×1 uses

```python
CHAT_SKILLS
```

**`ChatTools`** · `src/lib/assistant/chat_tools.py:120-224` · class · ×1 files · ×1 uses

```python
class ChatTools
```

Runs the tool calls of one turn.

**`FigureNotDrawable`** · `src/lib/assistant/plot_image.py:78-79` · class · ×1 files · ×1 uses

```python
class FigureNotDrawable(PlotImageFailed)
```

Plotly itself fails on the figure, so the user would see no plot either. The message is for the script's author.

**`PLOTLY_MEDIA_TYPE`** · `src/lib/assistant/sandbox_files.py:17` · constant · ×1 files · ×1 uses

```python
PLOTLY_MEDIA_TYPE
```

**`PlotFailed`** · `src/lib/assistant/plots.py:102-103` · class · ×1 files · ×1 uses

```python
class PlotFailed(Exception)
```

The script failed or left no figure. The message tells its author why.

**`PlotImageFailed`** · `src/lib/assistant/plot_image.py:74-75` · class · ×1 files · ×1 uses

```python
class PlotImageFailed(Exception)
```

The image could not be drawn. The message says why.

**`SYS_OCR_TEXT_EXTRACTION`** · `src/lib/assistant/non_user_prompts.py:4-24` · constant · ×1 files · ×1 uses

```python
SYS_OCR_TEXT_EXTRACTION
```

**`ToolOptions`** · `src/lib/assistant/chat_tools.py:67-69` · class · ×1 files · ×2 uses

```python
class ToolOptions(BaseModel)
```

**`called_skill`** · `src/lib/assistant/chat_skills.py:44-53` · function · ×1 files · ×1 uses

```python
def called_skill(message: str) -> tuple[ChatSkill, str] | None
```

The skill the typed text of *message* opens with and what it asks of it, attached files included. None when it calls none.

**`offered_tools`** · `src/lib/assistant/chat_tools.py:95-101` · function · ×1 files · ×1 uses

```python
async def offered_tools(chat_id: str = "", *, has_host_access: bool) -> list[Tool]
```

Every tool a chat may call, fewer without host access.

**`resolve_chat_image_paths`** · `src/lib/assistant/image_paths.py:52-69` · function · ×1 files · ×1 uses

```python
def resolve_chat_image_paths(
    chat_id: str,
    slug: str | None,
    images: list[str],
    downscale: bool,
    assets: AssetStore,
) -> list[bytes | str]
```

The uploads *images* name, each once. Missing ones and names of anything but a chat upload are skipped.

images : list[str]
    with a `/` -> storage key of an upload of any of the user's chats
    bare name -> an upload of this chat, as older clients send it

**`stream_chat_with_tools`** · `src/lib/assistant/chat_tools.py:227-241` · function · ×1 files · ×1 uses

```python
async def stream_chat_with_tools(
    tools: ChatTools,
    *,
    enabled: list[str],
    **turn: Any,  # noqa: ANN401 - the turn's fields pass through to the loop
) -> AsyncGenerator[tuple[str, Any], None]
```

Stream the events of a turn that may call the *enabled* tools.
