# `genai-host/src/tools/plot.ts`

The agent tool that draws an interactive Plotly figure, as numbered drafts first, then shown to the user.

Consumes:
- The backend's script sandbox and plot image routes
- A figure file of the working directory

Provides:
- A draft with its image and number; editing a draft's script by exact replacement
- A shown plot as a UI-only part, or as structured result for a chat

Invariants:
- Showing a draft neither runs its script again nor redraws it
- A chat passes only a script

State:
- Drafts per session in memory, at most 64 MB over all, oldest dropped; lost on restart

Facts:
- A figure over 8 MB is refused
- A failed script still gets a number so it can be repaired by edits
- The tool tolerates models filling every field with null or passing numbers as text

## Directory

- [`genai-host/src/tools/`](../tools.md)

## Imports

- [`genai-host/src/json.ts`](../json.ts.md)
- [`genai-host/src/tools/backend.ts`](backend.ts.md)
- [`genai-host/src/tools/chatTools.ts`](chatTools.ts.md)
- [`genai-host/src/tools/deps.ts`](deps.ts.md)
- [`genai-host/src/tools/preview.ts`](preview.ts.md)
- [`genai-host/src/tools/widget.ts`](widget.ts.md)

## Imported by

- [`genai-host/src/tools/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`plotTools`](#interface-plotTools) | constant | ×1 | ×1 |  | `genai-host/src/tools/plot.ts:107-248` |

<a id="interface-plotTools"></a>

**`plotTools`** · `genai-host/src/tools/plot.ts:107-248` · constant · ×1 files · ×1 uses

```ts
export const plotTools: ToolFactory
```
