# `src/frontend/features/mobile/thread/transcriptParts.tsx`

How each kind of transcript entry looks on the phone: messages, reasoning, tool calls, notices and injected context.

The pieces for messages, reasoning and tool calls take plain values, so the phone's chat view uses those for messages and tool calls too; only the item renderer knows agent threads. Reasoning, tool calls and injected context are folded to one line and open on tap; messages, shell runs and a merged wave's summary show in full.

Consumes:
- Thread items and the shared readers of their payloads, worded as on the desktop
- The factory notice reader and the desktop's drawing of a notice's body and of a merged wave's summary
- The id of the shown thread from a context, to read a plot's figure

Provides:
- Message and tool-call pieces for both agent threads and chats
- The rendering of every kind of thread item
- One row for a run of tool calls and thoughts

Invariants:
- The desktop's renderer registrations are not used here, so a new kind of item needs its own rendering in this file; a new UI part shows as raw text or JSON until it gets one
- Nothing depends on hover, and folds are at least 44 px high

Facts:
- Harness items stay hidden except displayed custom messages, whose text shows as Markdown
- A tool call without an answer counts as running only while the thread runs
- An ended background process without recorded output part does not open
- Each injection of factory notices is a row of its own; neighbouring ones are not joined as on the desktop

## Directory

- [`src/frontend/features/mobile/thread/`](../thread.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/content/WholeOutput.tsx`](../../../components/content/WholeOutput.tsx.md)
- [`src/frontend/components/content/markdown/MarkdownRenderer.tsx`](../../../components/content/markdown/MarkdownRenderer.tsx.md)
- [`src/frontend/features/mobile/routes.ts`](../routes.ts.md)
- [`src/frontend/features/mobile/thread/shown.tsx`](shown.tsx.md)
- [`src/frontend/features/mobile/thread/transcriptRows.ts`](transcriptRows.ts.md)
- [`src/frontend/features/pi/FactoryNoticeRows.tsx`](../../pi/FactoryNoticeRows.tsx.md)
- [`src/frontend/features/pi/ThreadPlot.tsx`](../../pi/ThreadPlot.tsx.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/factoryNotices.ts`](../../../lib/domain/factoryNotices.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../../lib/domain/threads.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/mobile/chat/ChatConversation.tsx`](../chat/ChatConversation.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadConversation.tsx`](ThreadConversation.tsx.md)
- [`src/frontend/features/mobile/thread/TranscriptList.tsx`](TranscriptList.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AssistantMessage`](#interface-AssistantMessage) | function | ×1 | ×2 | The agent's reply as markdown; `streaming` while it is still being written. | `src/frontend/features/mobile/thread/transcriptParts.tsx:74-80` |
| [`NOTICE_TONE`](#interface-NOTICE_TONE) | constant | ×1 | ×1 |  | `src/frontend/features/mobile/thread/transcriptParts.tsx:270` |
| [`ReasoningBlock`](#interface-ReasoningBlock) | function | ×1 | ×1 | Reasoning, folded to one "Thinking" row. | `src/frontend/features/mobile/thread/transcriptParts.tsx:113-119` |
| [`StepGroup`](#interface-StepGroup) | constant | ×1 | ×1 | Consecutive tool calls and thoughts as one row; a single one shows as itself. | `src/frontend/features/mobile/thread/transcriptParts.tsx:334-354` |
| [`ToolCallRow`](#interface-ToolCallRow) | function | ×1 | ×1 | One tool call as a single row; a tap opens its input (a codemode call's script), output and the calls it made. | `src/frontend/features/mobile/thread/transcriptParts.tsx:180-197` |
| [`TranscriptItemView`](#interface-TranscriptItemView) | constant | ×1 | ×2 | One thread item at phone width; `isThreadRunning` marks a tool call without answer as running. | `src/frontend/features/mobile/thread/transcriptParts.tsx:273-319` |
| [`TranscriptThreadContext`](#interface-TranscriptThreadContext) | constant | ×1 | ×2 | The thread whose items are drawn: a plot's figure is read from it. | `src/frontend/features/mobile/thread/transcriptParts.tsx:209` |
| [`UserMessage`](#interface-UserMessage) | function | ×1 | ×2 | The user's message: a right-aligned bubble with its markdown, attached images and context labels. | `src/frontend/features/mobile/thread/transcriptParts.tsx:55-71` |
| [`ToolCallRowProps`](#interface-ToolCallRowProps) | interface | ×0 | ×0 |  | `src/frontend/features/mobile/thread/transcriptParts.tsx:121-135` |
| [`argumentPreview`](#interface-argumentPreview) | function | ×0 | ×0 | What a tool call's arguments are about, in one line: its command or path, else its first text argument. | `src/frontend/features/mobile/thread/transcriptParts.tsx:138-144` |

<a id="interface-AssistantMessage"></a>

**`AssistantMessage`** · `src/frontend/features/mobile/thread/transcriptParts.tsx:74-80` · function · ×1 files · ×2 uses

```tsx
export function AssistantMessage({ text, streaming = false }: { text: string; streaming?: boolean })
```

The agent's reply as markdown; `streaming` while it is still being written.

<a id="interface-NOTICE_TONE"></a>

**`NOTICE_TONE`** · `src/frontend/features/mobile/thread/transcriptParts.tsx:270` · constant · ×1 files · ×1 uses

```tsx
export const NOTICE_TONE
```

<a id="interface-ReasoningBlock"></a>

**`ReasoningBlock`** · `src/frontend/features/mobile/thread/transcriptParts.tsx:113-119` · function · ×1 files · ×1 uses

```tsx
export function ReasoningBlock({ text }: { text: string })
```

Reasoning, folded to one "Thinking" row.

<a id="interface-StepGroup"></a>

**`StepGroup`** · `src/frontend/features/mobile/thread/transcriptParts.tsx:334-354` · constant · ×1 files · ×1 uses

```tsx
export const StepGroup
```

Consecutive tool calls and thoughts as one row; a single one shows as itself.

<a id="interface-ToolCallRow"></a>

**`ToolCallRow`** · `src/frontend/features/mobile/thread/transcriptParts.tsx:180-197` · function · ×1 files · ×1 uses

```tsx
export function ToolCallRow({ name, input, output, shortened, isError = false, isRunning = false, images = [], nestedCalls = [] }: ToolCallRowProps)
```

One tool call as a single row; a tap opens its input (a codemode call's script), output and the calls it made.

<a id="interface-TranscriptItemView"></a>

**`TranscriptItemView`** · `src/frontend/features/mobile/thread/transcriptParts.tsx:273-319` · constant · ×1 files · ×2 uses

```tsx
export const TranscriptItemView
```

One thread item at phone width; `isThreadRunning` marks a tool call without answer as running.

<a id="interface-TranscriptThreadContext"></a>

**`TranscriptThreadContext`** · `src/frontend/features/mobile/thread/transcriptParts.tsx:209` · constant · ×1 files · ×2 uses

```tsx
export const TranscriptThreadContext
```

The thread whose items are drawn: a plot's figure is read from it.

<a id="interface-UserMessage"></a>

**`UserMessage`** · `src/frontend/features/mobile/thread/transcriptParts.tsx:55-71` · function · ×1 files · ×2 uses

```tsx
export function UserMessage({ text, images = [], contextLabels = [] }: { text: string; images?: readonly ThreadImage[]; contextLabels?: readonly string[] })
```

The user's message: a right-aligned bubble with its markdown, attached images and context labels.

<a id="interface-ToolCallRowProps"></a>

**`ToolCallRowProps`** · `src/frontend/features/mobile/thread/transcriptParts.tsx:121-135` · interface · ×0 files · ×0 uses

```tsx
export interface ToolCallRowProps
```

<a id="interface-argumentPreview"></a>

**`argumentPreview`** · `src/frontend/features/mobile/thread/transcriptParts.tsx:138-144` · function · ×0 files · ×0 uses

```tsx
export function argumentPreview(input: Json): string
```

What a tool call's arguments are about, in one line: its command or path, else its first text argument.
