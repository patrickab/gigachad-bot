# `src/frontend/features/conversation/tools`

?

## Parent

- [`src/frontend/features/conversation/`](../conversation.md)

## Contents

| Name                                                | Description |
| --------------------------------------------------- | --- |
| [`CodemodeTool.tsx`](tools/CodemodeTool.tsx.md)     | The `codemode` tool's row (contract codemode-calls): the default tool row with the script as highlighted JavaScript in… |
| [`DiffView.tsx`](tools/DiffView.tsx.md)             | Ported from kahme247/ompweb components/MessageView-diff-view.tsx (MIT, Copyright (c) 2026 agegr). |
| [`HtmlFrame.tsx`](tools/HtmlFrame.tsx.md)           | Shows an untrusted HTML document from an agent's tool inline in a tool row. |
| [`ProcessDetails.tsx`](tools/ProcessDetails.tsx.md) | Ported from kahme247/ompweb components/ChatWindow-transcript-group-row.tsx (MIT, Copyright (c) 2026 agegr). |
| [`ToolCallRow.tsx`](tools/ToolCallRow.tsx.md)       | Ported from kahme247/ompweb components/MessageView.tsx (MIT, Copyright (c) 2026 agegr). The default tool row of the Pi… |
| [`format.ts`](tools/format.ts.md)                   | Ported from kahme247/ompweb components/MessageView-tool-format.ts (MIT, Copyright (c) 2026 agegr). |
| [`htmlOutput.tsx`](tools/htmlOutput.tsx.md)         | Registers the `text/html` tool output renderer: output that is a full HTML document, or that holds ```html fences,… |
| [`patch.ts`](tools/patch.ts.md)                     | Ported from kahme247/ompweb lib/patch.ts (MIT, Copyright (c) 2026 agegr). |
| [`renderers.ts`](tools/renderers.ts.md)             | The tool rows' extension points, shared by the Pi transcript and the chat: native React UI for a tool, its display… |
| [`tools.css`](tools/tools.css.md)                   | Ported from kahme247/ompweb app/globals.css (MIT, Copyright (c) 2026 agegr). |
| [`types.ts`](tools/types.ts.md)                     | A tool call and its run as a tool row reads them: Pi's protocol shapes (`features/pi/types.ts` re-exports them), which… |

## Imports from

- [`src/frontend/components/ui/`](../../components/ui.md)
- [`src/frontend/hooks/`](../../hooks.md)
- [`src/frontend/lib/`](../../lib.md)
- [`src/frontend/lib/domain/`](../../lib/domain.md)
- [`src/frontend/packages/chat-ui/src/`](../../packages/chat-ui/src.md)

## Imported by

- [`src/frontend/features/chat/`](../chat.md)
- [`src/frontend/features/pi/`](../pi.md)
- [`src/frontend/features/pi/tools/`](../pi/tools.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ToolRun`](tools/types.ts.md#interface-ToolRun) | interface | ×4 | ×5 | Live state of one tool call, keyed by `toolCallId`, from `tool_execution_*` events. | `src/frontend/features/conversation/tools/types.ts:15-21` |
| [`formatDuration`](tools/format.ts.md#interface-formatDuration) | function | ×4 | ×4 | Seconds label for a run duration (`0.4s`, `12s`). | `src/frontend/features/conversation/tools/format.ts:123-126` |
| [`ToolCall`](tools/types.ts.md#interface-ToolCall) | interface | ×3 | ×4 | `nestedCalls`: the calls the tool made while it ran (a codemode script's), as the thread transcript carries them. | `src/frontend/features/conversation/tools/types.ts:12` |
| [`registerToolRenderer`](tools/renderers.ts.md#interface-registerToolRenderer) | function | ×3 | ×2 | Render `toolName`'s calls with `render`, in place of an earlier registration of that name. | `src/frontend/features/conversation/tools/renderers.ts:26-28` |
| [`renderToolCall`](tools/renderers.ts.md#interface-renderToolCall) | function | ×3 | ×2 | `call` through its tool's renderer, which gets `fallback` (the default row) as `next`; `fallback()` without one. | `src/frontend/features/conversation/tools/renderers.ts:31-34` |
| [`ImageContent`](tools/types.ts.md#interface-ImageContent) | interface | ×2 | ×4 |  | `src/frontend/features/conversation/tools/types.ts:5` |
| [`TextContent`](tools/types.ts.md#interface-TextContent) | interface | ×2 | ×5 |  | `src/frontend/features/conversation/tools/types.ts:4` |
| [`ToolCallRow`](tools/ToolCallRow.tsx.md#interface-ToolCallRow) | constant | ×2 | ×2 | One collapsible activity row for a Pi tool call: status, tool, preview, duration; expanded shows input, output and… | `src/frontend/features/conversation/tools/ToolCallRow.tsx:140-271` |
| [`MediaImage`](tools/types.ts.md#interface-MediaImage) | interface | ×1 | ×0 | A tool-result image stored under the sha256 of its bytes. | `src/frontend/features/conversation/tools/types.ts:7` |
| [`PairedResult`](tools/DiffView.tsx.md#interface-PairedResult) | function | ×1 | ×1 | Plain tool output text, red when the tool failed. | `src/frontend/features/conversation/tools/DiffView.tsx:81-87` |
| [`ProcessDetails`](tools/ProcessDetails.tsx.md#interface-ProcessDetails) | function | ×1 | ×2 | Folded "Process details · N messages · M tool calls" toggle; `children` renders only while expanded. `forceOpen` holds… | `src/frontend/features/conversation/tools/ProcessDetails.tsx:30-51` |
| [`ProcessSummary`](tools/ProcessDetails.tsx.md#interface-ProcessSummary) | function | ×1 | ×1 | One quiet line for all the activity of a collapsed turn: the counts alone, the rows are in the open turn. | `src/frontend/features/conversation/tools/ProcessDetails.tsx:20-27` |
| [`ToolImage`](tools/types.ts.md#interface-ToolImage) | type | ×1 | ×1 | An image block of a tool result: a stored one, or inline base64 when pi-host could not store it. | `src/frontend/features/conversation/tools/types.ts:9` |

**`ToolRun`** · `src/frontend/features/conversation/tools/types.ts:15-21` · interface · ×4 files · ×5 uses

```ts
export interface ToolRun
```

Live state of one tool call, keyed by `toolCallId`, from `tool_execution_*` events.

**`formatDuration`** · `src/frontend/features/conversation/tools/format.ts:123-126` · function · ×4 files · ×4 uses

```ts
export function formatDuration(durationMs: number): string
```

Seconds label for a run duration (`0.4s`, `12s`).

**`ToolCall`** · `src/frontend/features/conversation/tools/types.ts:12` · interface · ×3 files · ×4 uses

```ts
export interface ToolCall
```

`nestedCalls`: the calls the tool made while it ran (a codemode script's), as the thread transcript carries them.

**`registerToolRenderer`** · `src/frontend/features/conversation/tools/renderers.ts:26-28` · function · ×3 files · ×2 uses

```ts
export function registerToolRenderer(toolName: string, render: ToolRenderer): void
```

Render `toolName`'s calls with `render`, in place of an earlier registration of that name.

**`renderToolCall`** · `src/frontend/features/conversation/tools/renderers.ts:31-34` · function · ×3 files · ×2 uses

```ts
export function renderToolCall(call: ToolCall, run: ToolRun | undefined, fallback: () => ReactNode): ReactNode
```

`call` through its tool's renderer, which gets `fallback` (the default row) as `next`; `fallback()` without one.

**`ImageContent`** · `src/frontend/features/conversation/tools/types.ts:5` · interface · ×2 files · ×4 uses

```ts
export interface ImageContent
```

**`TextContent`** · `src/frontend/features/conversation/tools/types.ts:4` · interface · ×2 files · ×5 uses

```ts
export interface TextContent
```

**`ToolCallRow`** · `src/frontend/features/conversation/tools/ToolCallRow.tsx:140-271` · constant · ×2 files · ×2 uses

```tsx
export const ToolCallRow
```

One collapsible activity row for a Pi tool call: status, tool, preview, duration; expanded shows input, output and nested calls.

**`MediaImage`** · `src/frontend/features/conversation/tools/types.ts:7` · interface · ×1 files · ×0 uses

```ts
export interface MediaImage
```

A tool-result image stored under the sha256 of its bytes.

**`PairedResult`** · `src/frontend/features/conversation/tools/DiffView.tsx:81-87` · function · ×1 files · ×1 uses

```tsx
export function PairedResult({ text, isEmpty, isError }: { text: string; isEmpty: boolean; isError: boolean })
```

Plain tool output text, red when the tool failed.

**`ProcessDetails`** · `src/frontend/features/conversation/tools/ProcessDetails.tsx:30-51` · function · ×1 files · ×2 uses

```tsx
export function ProcessDetails({ messageCount, toolCallCount, forceOpen = false, children }: { messageCount: number; toolCallCount: number; forceOpen?: boolean; children: () => ReactNode }): JSX.Element
```

Folded "Process details · N messages · M tool calls" toggle; `children` renders only while expanded. `forceOpen` holds it open.

**`ProcessSummary`** · `src/frontend/features/conversation/tools/ProcessDetails.tsx:20-27` · function · ×1 files · ×1 uses

```tsx
export function ProcessSummary({ messageCount, toolCallCount }: { messageCount: number; toolCallCount: number }): JSX.Element
```

One quiet line for all the activity of a collapsed turn: the counts alone, the rows are in the open turn.

**`ToolImage`** · `src/frontend/features/conversation/tools/types.ts:9` · type · ×1 files · ×1 uses

```ts
export type ToolImage
```

An image block of a tool result: a stored one, or inline base64 when pi-host could not store it.
