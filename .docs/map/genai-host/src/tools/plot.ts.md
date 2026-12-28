# `genai-host/src/tools/plot.ts`

The agent tool that draws an interactive Plotly figure, as numbered drafts first, then shown to the user.

Consumes:
- The backend's script sandbox and plot image routes
- A figure file of the working directory

Provides:
- A draft with its image and number; editing a draft's script by exact replacement
- A shown plot as a UI-only part, or as structured result for a chat

Invariants:
- Showing a draft must not run its script again: random numbers or the time would draw a plot the agent has not seen
- The published part `{title, script, figure}` under the tool name `show_plot` is read by lib.threads.thread_ui_parts (`PLOT_TOOL`) and by the frontend's ThreadWidgets.tsx
- Role `chat` gets no `file` and publishes no part: its caller reads the draft and the shown plot from the result's `structured` content
- `DRAWING_WIDTH` and `ROW_HEIGHT` must equal `_WIDTH` and `_ROW_HEIGHT` of src/lib/assistant/plot_image.py

State:
- Drafts per session in memory, at most 64 MB over all, oldest dropped; lost on restart

Facts:
- Draft images reach the user too: a thread draws every image a tool answers, and lib.assistant.chat_tools stores them for a chat
- The description's rules for a plot's style are the owner's: change their wording only on the owner's word
- A figure over 16 MB is refused
- A failed script still gets a number so it can be repaired by edits

## Directory

- [`genai-host/src/tools/`](../tools.md)

## Imports

- [`genai-host/src/json.ts`](../json.ts.md)
- [`genai-host/src/tools/backend.ts`](backend.ts.md)
- [`genai-host/src/tools/chatTools.ts`](chatTools.ts.md)
- [`genai-host/src/tools/deps.ts`](deps.ts.md)
- [`genai-host/src/tools/edits.ts`](edits.ts.md)
- [`genai-host/src/tools/preview.ts`](preview.ts.md)

## Imported by

- [`genai-host/src/tools/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`plotTools`](#interface-plotTools) | constant | ×1 | ×1 |  | `genai-host/src/tools/plot.ts:138-303` |

<a id="interface-plotTools"></a>

**`plotTools`** · `genai-host/src/tools/plot.ts:138-303` · constant · ×1 files · ×1 uses

```ts
export const plotTools: ToolFactory
```
