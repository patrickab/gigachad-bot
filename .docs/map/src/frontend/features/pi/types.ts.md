# `src/frontend/features/pi/types.ts`

Defines the shapes of Pi's custom messages and their content as the Pi tab reads them.

Consumes:
- Pi's message shapes, of which the app reads a subset
- The tool call and content shapes shared with the chat, passed on from here

Provides:
- The Pi data shapes for the Pi tab; a thread's commands and dialogs use the harness-neutral types of `lib/domain/threads` instead

Invariants:
- The shapes are a subset of what Pi sends: unknown fields must be tolerated

Facts:
- A custom message's `details` is the sending extension's data for its renderer, never sent to the model

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/features/conversation/tools/types.ts`](../conversation/tools/types.ts.md)

## Imported by

- [`src/frontend/features/pi/PiComposer.tsx`](PiComposer.tsx.md)
- [`src/frontend/features/pi/SubagentMessages.tsx`](SubagentMessages.tsx.md)
- [`src/frontend/features/pi/ThreadTranscript.tsx`](ThreadTranscript.tsx.md)
- [`src/frontend/features/pi/VideoPreview.tsx`](VideoPreview.tsx.md)
- [`src/frontend/features/pi/renderers.ts`](renderers.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CustomMessage`](#interface-CustomMessage) | interface | ×3 | ×5 | `details` is the sending extension's own data for its renderer, never sent to the model. | `src/frontend/features/pi/types.ts:8` |
| [`ImageContent`](../conversation/tools/types.ts.md#interface-ImageContent) | re-export | ×1 | ×1 | from src/frontend/features/conversation/tools/types.ts | `src/frontend/features/pi/types.ts:5` |
| [`ToolCall`](../conversation/tools/types.ts.md#interface-ToolCall) | re-export | ×1 | ×2 | from src/frontend/features/conversation/tools/types.ts | `src/frontend/features/pi/types.ts:5` |
| [`ToolRun`](../conversation/tools/types.ts.md#interface-ToolRun) | re-export | ×1 | ×2 | from src/frontend/features/conversation/tools/types.ts | `src/frontend/features/pi/types.ts:5` |
| [`TextContent`](../conversation/tools/types.ts.md#interface-TextContent) | re-export | ×0 | ×0 | from src/frontend/features/conversation/tools/types.ts | `src/frontend/features/pi/types.ts:5` |

<a id="interface-CustomMessage"></a>

**`CustomMessage`** · `src/frontend/features/pi/types.ts:8` · interface · ×3 files · ×5 uses

```ts
export interface CustomMessage
```

`details` is the sending extension's own data for its renderer, never sent to the model.

<a id="interface-ImageContent"></a>

**`ImageContent`** · `src/frontend/features/pi/types.ts:5` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/features/conversation/tools/types.ts`](../conversation/tools/types.ts.md#interface-ImageContent)

<a id="interface-ToolCall"></a>

**`ToolCall`** · `src/frontend/features/pi/types.ts:5` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/features/conversation/tools/types.ts`](../conversation/tools/types.ts.md#interface-ToolCall)

<a id="interface-ToolRun"></a>

**`ToolRun`** · `src/frontend/features/pi/types.ts:5` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/features/conversation/tools/types.ts`](../conversation/tools/types.ts.md#interface-ToolRun)

<a id="interface-TextContent"></a>

**`TextContent`** · `src/frontend/features/pi/types.ts:5` · re-export · ×0 files · ×0 uses

Defined in [`src/frontend/features/conversation/tools/types.ts`](../conversation/tools/types.ts.md#interface-TextContent)
