# `src/frontend/features/mobile/thread/transcriptParts.tsx`

How each kind of transcript entry looks on the phone: messages, reasoning, tool calls, notices and injected context.

The pieces for messages, reasoning and tool calls take plain values, so the phone's chat view uses those for messages and tool calls too; only the item renderer knows agent threads. Reasoning, tool calls and injected context are folded to one line and open on tap; messages and shell runs show in full.

Consumes:
- Thread items and the shared readers of their payloads, worded as on the desktop

Provides:
- Message and tool-call pieces for both agent threads and chats
- The rendering of every kind of thread item

Invariants:
- Desktop renderers are not used here, so a new kind of item needs its own rendering in this file; a new UI part shows as raw text or JSON until it gets one
- Nothing depends on hover, and folds are at least 44 px high

Facts:
- Widgets and file previews show only as a line with their title
- Harness items stay hidden except displayed custom messages
- A tool call without an answer counts as running only while the thread runs
- An ended background process without recorded output part does not open

## Directory

- [`src/frontend/features/mobile/thread/`](../thread.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/features/mobile/routes.ts`](../routes.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../../lib/domain/threads.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/mobile/chat/ChatConversation.tsx`](../chat/ChatConversation.tsx.md)
- [`src/frontend/features/mobile/thread/TranscriptList.tsx`](TranscriptList.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AssistantMessage`](#interface-AssistantMessage) | function | ×1 | ×1 | The agent's reply as markdown; `streaming` while it is still being written. | `src/frontend/features/mobile/thread/transcriptParts.tsx:63-69` |
| [`ToolCallRow`](#interface-ToolCallRow) | function | ×1 | ×1 | One tool call as a single row; a tap opens its input (a codemode call's script), output and the calls it made. | `src/frontend/features/mobile/thread/transcriptParts.tsx:167-182` |
| [`TranscriptItemView`](#interface-TranscriptItemView) | constant | ×1 | ×2 | One thread item at phone width; `isThreadRunning` marks a tool call without answer as running. | `src/frontend/features/mobile/thread/transcriptParts.tsx:233-276` |
| [`UserMessage`](#interface-UserMessage) | function | ×1 | ×1 | The user's message: a right-aligned bubble with its markdown, attached images and context labels. | `src/frontend/features/mobile/thread/transcriptParts.tsx:44-60` |
| [`ReasoningBlock`](#interface-ReasoningBlock) | function | ×0 | ×0 | Reasoning, folded to one "Thinking" row. | `src/frontend/features/mobile/thread/transcriptParts.tsx:102-108` |
| [`ToolCallRowProps`](#interface-ToolCallRowProps) | interface | ×0 | ×0 |  | `src/frontend/features/mobile/thread/transcriptParts.tsx:110-122` |
| [`argumentPreview`](#interface-argumentPreview) | function | ×0 | ×0 | What a tool call's arguments are about, in one line: its command or path, else its first text argument. | `src/frontend/features/mobile/thread/transcriptParts.tsx:125-131` |

<a id="interface-AssistantMessage"></a>

**`AssistantMessage`** · `src/frontend/features/mobile/thread/transcriptParts.tsx:63-69` · function · ×1 files · ×1 uses

```tsx
export function AssistantMessage({ text, streaming = false }: { text: string; streaming?: boolean })
```

The agent's reply as markdown; `streaming` while it is still being written.

<a id="interface-ToolCallRow"></a>

**`ToolCallRow`** · `src/frontend/features/mobile/thread/transcriptParts.tsx:167-182` · function · ×1 files · ×1 uses

```tsx
export function ToolCallRow({ name, input, output, isError = false, isRunning = false, images = [], nestedCalls = [] }: ToolCallRowProps)
```

One tool call as a single row; a tap opens its input (a codemode call's script), output and the calls it made.

<a id="interface-TranscriptItemView"></a>

**`TranscriptItemView`** · `src/frontend/features/mobile/thread/transcriptParts.tsx:233-276` · constant · ×1 files · ×2 uses

```tsx
export const TranscriptItemView
```

One thread item at phone width; `isThreadRunning` marks a tool call without answer as running.

<a id="interface-UserMessage"></a>

**`UserMessage`** · `src/frontend/features/mobile/thread/transcriptParts.tsx:44-60` · function · ×1 files · ×1 uses

```tsx
export function UserMessage({ text, images = [], contextLabels = [] }: { text: string; images?: readonly ThreadImage[]; contextLabels?: readonly string[] })
```

The user's message: a right-aligned bubble with its markdown, attached images and context labels.

<a id="interface-ReasoningBlock"></a>

**`ReasoningBlock`** · `src/frontend/features/mobile/thread/transcriptParts.tsx:102-108` · function · ×0 files · ×0 uses

```tsx
export function ReasoningBlock({ text }: { text: string })
```

Reasoning, folded to one "Thinking" row.

<a id="interface-ToolCallRowProps"></a>

**`ToolCallRowProps`** · `src/frontend/features/mobile/thread/transcriptParts.tsx:110-122` · interface · ×0 files · ×0 uses

```tsx
export interface ToolCallRowProps
```

<a id="interface-argumentPreview"></a>

**`argumentPreview`** · `src/frontend/features/mobile/thread/transcriptParts.tsx:125-131` · function · ×0 files · ×0 uses

```tsx
export function argumentPreview(input: Json): string
```

What a tool call's arguments are about, in one line: its command or path, else its first text argument.
