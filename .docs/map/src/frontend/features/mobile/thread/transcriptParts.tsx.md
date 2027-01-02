# `src/frontend/features/mobile/thread/transcriptParts.tsx`

How each kind of transcript entry looks on the phone: messages, reasoning, tool calls, notices and injected context.

The pieces for messages, reasoning and tool calls take plain values, so the phone's chat view uses them too; only the item renderer knows agent threads. Reasoning, tool calls, injected, pruned and folded context and the text of a called skill are folded to one line and open on tap; messages, shell runs, saved notes and a merged wave's summary show in full.

Consumes:
- Thread items and the shared readers of their payloads, worded as on the desktop
- The factory notice reader and the desktop's drawing of a notice's body and of a merged wave's summary
- The shared splitting of a sent prompt into skill call, notices to the agent and typed text
- The id of the shown thread from a context, to read a plot's figure

Provides:
- Message, reasoning and tool-call pieces for both agent threads and chats
- The rendering of every kind of thread item
- One row for a run of tool calls and thoughts

Invariants:
- The desktop's renderer registrations are not used here, so a new kind of item needs its own rendering in this file, which the type check reports; a new UI part shows as raw text or JSON until it gets one
- Nothing depends on hover, and folds are at least 44 px high

Facts:
- A user message's notices to the agent, such as `!` output, are not shown
- Harness items stay hidden except displayed custom messages, whose text shows as Markdown
- A tool call without an answer counts as running only while the thread runs, and shows what it printed so far then
- An ended background process without recorded output part does not open
- Each injection of factory notices is a row of its own; neighbouring ones are not joined as on the desktop
- A saved zettelkasten note is a card that opens nothing: the phone has no page for it

## Directory

- [`src/frontend/features/mobile/thread/`](../thread.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/content/WholeOutput.tsx`](../../../components/content/WholeOutput.tsx.md)
- [`src/frontend/components/content/markdown/MarkdownRenderer.tsx`](../../../components/content/markdown/MarkdownRenderer.tsx.md)
- [`src/frontend/features/mobile/thread/shown.tsx`](shown.tsx.md)
- [`src/frontend/features/mobile/thread/transcriptRows.ts`](transcriptRows.ts.md)
- [`src/frontend/features/threads/FactoryNoticeRows.tsx`](../../threads/FactoryNoticeRows.tsx.md)
- [`src/frontend/features/threads/ThreadPlot.tsx`](../../threads/ThreadPlot.tsx.md)
- [`src/frontend/features/threads/skillText.ts`](../../threads/skillText.ts.md)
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
| [`AssistantMessage`](#interface-AssistantMessage) | function | ×1 | ×2 |  | `src/frontend/features/mobile/thread/transcriptParts.tsx:76-82` |
| [`NOTICE_TONE`](#interface-NOTICE_TONE) | constant | ×1 | ×1 |  | `src/frontend/features/mobile/thread/transcriptParts.tsx:297` |
| [`OpenImageContext`](#interface-OpenImageContext) | constant | ×1 | ×2 | Opens a transcript image in full screen. | `src/frontend/features/mobile/thread/transcriptParts.tsx:28` |
| [`ReasoningBlock`](#interface-ReasoningBlock) | function | ×1 | ×1 |  | `src/frontend/features/mobile/thread/transcriptParts.tsx:113-119` |
| [`StepGroup`](#interface-StepGroup) | constant | ×1 | ×1 |  | `src/frontend/features/mobile/thread/transcriptParts.tsx:353-373` |
| [`ToolCallRow`](#interface-ToolCallRow) | function | ×1 | ×1 |  | `src/frontend/features/mobile/thread/transcriptParts.tsx:177-194` |
| [`TranscriptItemView`](#interface-TranscriptItemView) | constant | ×1 | ×2 | Returns `ReactElement`, not `ReactNode`, which allows undefined: so the type check reports an item kind without a case | `src/frontend/features/mobile/thread/transcriptParts.tsx:300-339` |
| [`TranscriptThreadContext`](#interface-TranscriptThreadContext) | constant | ×1 | ×2 | The id of the thread whose items are drawn, to read a plot's figure from. | `src/frontend/features/mobile/thread/transcriptParts.tsx:216` |
| [`UserMessage`](#interface-UserMessage) | function | ×1 | ×2 |  | `src/frontend/features/mobile/thread/transcriptParts.tsx:45-74` |
| [`ToolCallRowProps`](#interface-ToolCallRowProps) | interface | ×0 | ×0 |  | `src/frontend/features/mobile/thread/transcriptParts.tsx:121-134` |
| [`argumentPreview`](#interface-argumentPreview) | function | ×0 | ×0 | One line of what a tool call works on: its command or path, else its first text argument. | `src/frontend/features/mobile/thread/transcriptParts.tsx:137-143` |

<a id="interface-AssistantMessage"></a>

**`AssistantMessage`** · `src/frontend/features/mobile/thread/transcriptParts.tsx:76-82` · function · ×1 files · ×2 uses

```tsx
export function AssistantMessage({ text, streaming = false }: { text: string; streaming?: boolean })
```

<a id="interface-NOTICE_TONE"></a>

**`NOTICE_TONE`** · `src/frontend/features/mobile/thread/transcriptParts.tsx:297` · constant · ×1 files · ×1 uses

```tsx
export const NOTICE_TONE
```

<a id="interface-OpenImageContext"></a>

**`OpenImageContext`** · `src/frontend/features/mobile/thread/transcriptParts.tsx:28` · constant · ×1 files · ×2 uses

```tsx
export const OpenImageContext
```

Opens a transcript image in full screen.

<a id="interface-ReasoningBlock"></a>

**`ReasoningBlock`** · `src/frontend/features/mobile/thread/transcriptParts.tsx:113-119` · function · ×1 files · ×1 uses

```tsx
export function ReasoningBlock({ text }: { text: string })
```

<a id="interface-StepGroup"></a>

**`StepGroup`** · `src/frontend/features/mobile/thread/transcriptParts.tsx:353-373` · constant · ×1 files · ×1 uses

```tsx
export const StepGroup
```

<a id="interface-ToolCallRow"></a>

**`ToolCallRow`** · `src/frontend/features/mobile/thread/transcriptParts.tsx:177-194` · function · ×1 files · ×1 uses

```tsx
export function ToolCallRow({ name, input, output, shortened, isError = false, isRunning = false, images = [], nestedCalls = [] }: ToolCallRowProps)
```

<a id="interface-TranscriptItemView"></a>

**`TranscriptItemView`** · `src/frontend/features/mobile/thread/transcriptParts.tsx:300-339` · constant · ×1 files · ×2 uses

```tsx
export const TranscriptItemView
```

Returns `ReactElement`, not `ReactNode`, which allows undefined: so the type check reports an item kind without a case

<a id="interface-TranscriptThreadContext"></a>

**`TranscriptThreadContext`** · `src/frontend/features/mobile/thread/transcriptParts.tsx:216` · constant · ×1 files · ×2 uses

```tsx
export const TranscriptThreadContext
```

The id of the thread whose items are drawn, to read a plot's figure from.

<a id="interface-UserMessage"></a>

**`UserMessage`** · `src/frontend/features/mobile/thread/transcriptParts.tsx:45-74` · function · ×1 files · ×2 uses

```tsx
export function UserMessage({ text, skill, images = [], contextLabels = [] }: {
  text: string
  /** The skill the message called. */
  skill?: SkillBlock
  images?: readonly ThreadImage[]
  contextLabels?: readonly string[]
})
```

<a id="interface-ToolCallRowProps"></a>

**`ToolCallRowProps`** · `src/frontend/features/mobile/thread/transcriptParts.tsx:121-134` · interface · ×0 files · ×0 uses

```tsx
export interface ToolCallRowProps
```

<a id="interface-argumentPreview"></a>

**`argumentPreview`** · `src/frontend/features/mobile/thread/transcriptParts.tsx:137-143` · function · ×0 files · ×0 uses

```tsx
export function argumentPreview(input: Json): string
```

One line of what a tool call works on: its command or path, else its first text argument.
