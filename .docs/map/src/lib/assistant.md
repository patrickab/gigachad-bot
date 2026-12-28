# `src/lib/assistant`

Gives the plain chat its tools and skills, and draws the plots that chats and agent threads show.

A plain chat is a conversation with a language model, as opposed to an agent thread, which runs in the agent engine. Its tools are gigachad's agent tools: `chat_tools.py` lists and calls them over genai-host's chat route, and `toolcalling.py` offers them to the model, runs the calls it makes, up to a fixed number per answer, and lets it answer in text. `plots.py` runs a model-written script in a disposable sandbox to get a Plotly figure and `plot_image.py` draws a figure or a diagram as a still image or PDF, both also for the agent threads' routes. `sandbox_files.py` stores a chat's plot files, and `chat_cleanup.py` releases what deleted chats leave behind.

## Parent

- [`src/lib/`](../lib.md)

## Contents

| Name                                                                | Description |
| ------------------------------------------------------------------- | --- |
| [`__init__.py`](assistant/__init__.py.md)                           | ? |
| [`agent_sandbox_adapter.py`](assistant/agent_sandbox_adapter.py.md) | Lets async backend code run Python scripts in the blocking native sandbox. |
| [`chat_cleanup.py`](assistant/chat_cleanup.py.md)                   | Release what deleted chats leave behind once a store deletion committed: uploads, derived data, sandbox state. |
| [`chat_skills.py`](assistant/chat_skills.py.md)                     | Defines the `$name` skills of the plain chat and recognises a message that calls one. |
| [`chat_tools.py`](assistant/chat_tools.py.md)                       | Offers the plain chat gigachad's tools for one turn and adds source citations and plot handling. |
| [`image_paths.py`](assistant/image_paths.py.md)                     | Loads the images a user uploaded to a chat so they can be sent along with a prompt. |
| [`non_user_prompts.py`](assistant/non_user_prompts.py.md)           | Holds the system prompt that makes a model transcribe an image into Markdown. |
| [`plot_image.py`](assistant/plot_image.py.md)                       | Turns a Plotly figure or a drawn diagram into a still PNG or PDF with a headless Chrome. |
| [`plots.py`](assistant/plots.py.md)                                 | Runs a model-written Python script in a sandbox and returns the Plotly figure it makes. |
| [`pyproject.toml`](assistant/pyproject.toml.md)                     | ? |
| [`sandbox_files.py`](assistant/sandbox_files.py.md)                 | Stores the figures and draft images of a chat's plots and deletes those nothing uses any more. |
| [`toolcalling.py`](assistant/toolcalling.py.md)                     | Runs a chat turn in which the model may call tools, gets their results and finally answers in text. |

## Imports from

- [`src/lib/content/`](content.md)
- [`src/lib/foundation/`](foundation.md)
- [`src/lib/model_access/`](model_access.md)
- [`src/lib/storage/`](storage.md)

## Imported by

- [`scripts/`](../../scripts.md)
- [`src/backend/routes/`](../backend/routes.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ChatCleanup`](assistant/chat_cleanup.py.md#interface-ChatCleanup) | class | ×3 | ×6 | Runs a chat-deleting store call, then releases what it deleted and clears each deleted chat's sandbox state. | `src/lib/assistant/chat_cleanup.py:13-39` |
| [`PLOTLY_MEDIA_TYPE`](assistant/sandbox_files.py.md#interface-PLOTLY_MEDIA_TYPE) | constant | ×2 | ×2 |  | `src/lib/assistant/sandbox_files.py:23` |
| [`SandboxFiles`](assistant/sandbox_files.py.md#interface-SandboxFiles) | class | ×2 | ×4 |  | `src/lib/assistant/sandbox_files.py:29-83` |
| [`SandboxRunner`](assistant/agent_sandbox_adapter.py.md#interface-SandboxRunner) | class | ×2 | ×3 |  | `src/lib/assistant/agent_sandbox_adapter.py:15-16` |
| [`AgentSandboxRunnerAdapter`](assistant/agent_sandbox_adapter.py.md#interface-AgentSandboxRunnerAdapter) | class | ×1 | ×1 | Bridge one application-lifetime native sandbox into asyncio. | `src/lib/assistant/agent_sandbox_adapter.py:19-32` |
| [`CHAT_SKILLS`](assistant/chat_skills.py.md#interface-CHAT_SKILLS) | constant | ×1 | ×1 |  | `src/lib/assistant/chat_skills.py:25-33` |
| [`ChatTools`](assistant/chat_tools.py.md#interface-ChatTools) | class | ×1 | ×1 | Runs the calls of one turn. Its labels stay unique across all of the turn's calls. | `src/lib/assistant/chat_tools.py:121-231` |
| [`FigureNotDrawable`](assistant/plot_image.py.md#interface-FigureNotDrawable) | class | ×1 | ×1 | Plotly itself fails on the figure, so the user would see no plot either; the message is for the script's author. | `src/lib/assistant/plot_image.py:88-89` |
| [`PlotFailed`](assistant/plots.py.md#interface-PlotFailed) | class | ×1 | ×1 | The script failed or left no figure; the message says why. | `src/lib/assistant/plots.py:111-112` |
| [`PlotImageFailed`](assistant/plot_image.py.md#interface-PlotImageFailed) | class | ×1 | ×1 | The figure could not be drawn as an image; the message says why. | `src/lib/assistant/plot_image.py:84-85` |
| [`SYS_OCR_TEXT_EXTRACTION`](assistant/non_user_prompts.py.md#interface-SYS_OCR_TEXT_EXTRACTION) | constant | ×1 | ×1 |  | `src/lib/assistant/non_user_prompts.py:8-28` |
| [`ToolOptions`](assistant/chat_tools.py.md#interface-ToolOptions) | class | ×1 | ×2 | The per-request settings the browser owns. | `src/lib/assistant/chat_tools.py:78-82` |
| [`called_skill`](assistant/chat_skills.py.md#interface-called_skill) | function | ×1 | ×1 | The skill the typed text of *message* opens with and what it asks of it, attached files included. None when it calls… | `src/lib/assistant/chat_skills.py:40-46` |
| [`offered_tools`](assistant/chat_tools.py.md#interface-offered_tools) | function | ×1 | ×1 | Every tool of the chat route for such a login. | `src/lib/assistant/chat_tools.py:107-110` |
| [`resolve_chat_image_paths`](assistant/image_paths.py.md#interface-resolve_chat_image_paths) | function | ×1 | ×1 | Load the named uploads, optionally downscaled to 2048 tokens. | `src/lib/assistant/image_paths.py:57-69` |
| [`stream_chat_with_tools`](assistant/chat_tools.py.md#interface-stream_chat_with_tools) | function | ×1 | ×1 | Stream a turn that may call the *enabled* tools. | `src/lib/assistant/chat_tools.py:234-248` |

**`ChatCleanup`** · `src/lib/assistant/chat_cleanup.py:13-39` · class · ×3 files · ×6 uses

```python
class ChatCleanup
```

Runs a chat-deleting store call, then releases what it deleted and clears each deleted chat's sandbox state.

**`PLOTLY_MEDIA_TYPE`** · `src/lib/assistant/sandbox_files.py:23` · constant · ×2 files · ×2 uses

```python
PLOTLY_MEDIA_TYPE
```

**`SandboxFiles`** · `src/lib/assistant/sandbox_files.py:29-83` · class · ×2 files · ×4 uses

```python
class SandboxFiles
```

**`SandboxRunner`** · `src/lib/assistant/agent_sandbox_adapter.py:15-16` · class · ×2 files · ×3 uses

```python
class SandboxRunner(Protocol)
```

**`AgentSandboxRunnerAdapter`** · `src/lib/assistant/agent_sandbox_adapter.py:19-32` · class · ×1 files · ×1 uses

```python
class AgentSandboxRunnerAdapter
```

Bridge one application-lifetime native sandbox into asyncio.

**`CHAT_SKILLS`** · `src/lib/assistant/chat_skills.py:25-33` · constant · ×1 files · ×1 uses

```python
CHAT_SKILLS
```

**`ChatTools`** · `src/lib/assistant/chat_tools.py:121-231` · class · ×1 files · ×1 uses

```python
class ChatTools
```

Runs the calls of one turn. Its labels stay unique across all of the turn's calls.

**`FigureNotDrawable`** · `src/lib/assistant/plot_image.py:88-89` · class · ×1 files · ×1 uses

```python
class FigureNotDrawable(PlotImageFailed)
```

Plotly itself fails on the figure, so the user would see no plot either; the message is for the script's author.

**`PlotFailed`** · `src/lib/assistant/plots.py:111-112` · class · ×1 files · ×1 uses

```python
class PlotFailed(Exception)
```

The script failed or left no figure; the message says why.

**`PlotImageFailed`** · `src/lib/assistant/plot_image.py:84-85` · class · ×1 files · ×1 uses

```python
class PlotImageFailed(Exception)
```

The figure could not be drawn as an image; the message says why.

**`SYS_OCR_TEXT_EXTRACTION`** · `src/lib/assistant/non_user_prompts.py:8-28` · constant · ×1 files · ×1 uses

```python
SYS_OCR_TEXT_EXTRACTION
```

**`ToolOptions`** · `src/lib/assistant/chat_tools.py:78-82` · class · ×1 files · ×2 uses

```python
class ToolOptions(BaseModel)
```

The per-request settings the browser owns.

**`called_skill`** · `src/lib/assistant/chat_skills.py:40-46` · function · ×1 files · ×1 uses

```python
def called_skill(message: str) -> tuple[ChatSkill, str] | None
```

The skill the typed text of *message* opens with and what it asks of it, attached files included. None when it calls none.

**`offered_tools`** · `src/lib/assistant/chat_tools.py:107-110` · function · ×1 files · ×1 uses

```python
async def offered_tools(chat_id: str = "", *, has_host_access: bool) -> list[Tool]
```

Every tool of the chat route for such a login.

**`resolve_chat_image_paths`** · `src/lib/assistant/image_paths.py:57-69` · function · ×1 files · ×1 uses

```python
def resolve_chat_image_paths(
    chat_id: str,
    slug: str | None,
    images: list[str],
    downscale: bool,
    assets: AssetStore,
) -> list[bytes | str]
```

Load the named uploads, optionally downscaled to 2048 tokens.

**`stream_chat_with_tools`** · `src/lib/assistant/chat_tools.py:234-248` · function · ×1 files · ×1 uses

```python
async def stream_chat_with_tools(
    tools: ChatTools,
    *,
    enabled: list[str],
    **turn: Any,  # noqa: ANN401 - the turn's fields pass through to the loop
) -> AsyncGenerator[tuple[str, Any], None]
```

Stream a turn that may call the *enabled* tools.
