# `src/frontend/features/mobile/thread/TranscriptList.tsx`

The scrolling transcript of an agent thread on the phone, kept smooth for thousands of items.

Consumes:
- The live transcript of the thread: finished items, the one being streamed and the run status

Provides:
- At the bottom: follows new content and shows only the newest 200 items
- Scrolled up: the first shown item is held, so arriving items neither remove nor move what is being read
- Showing earlier items keeps the reader's place; the earlier pages are dropped once the reader is back at the bottom

Invariants:
- Streamed text re-renders only the streaming row; this relies on rows being memoised per item

State:
- Index of the first shown item while the reader is scrolled up, in component state; null while following the bottom

Facts:
- The held position is an index, not an item id: it is capped at the newest page's start, as removed turns can shorten the transcript
- Off-screen rows skip layout and paint through CSS instead of a virtualization library
- The scroll height before earlier items are added must be recorded first, else the view jumps

## Directory

- [`src/frontend/features/mobile/thread/`](../thread.md)

## Imports

- [`src/frontend/components/ui/StatusDot.tsx`](../../../components/ui/StatusDot.tsx.md)
- [`src/frontend/features/mobile/thread/transcriptParts.tsx`](transcriptParts.tsx.md)
- [`src/frontend/features/mobile/thread/transcriptRows.ts`](transcriptRows.ts.md)
- [`src/frontend/features/threads/useThread.ts`](../../threads/useThread.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)

## Imported by

- [`src/frontend/features/mobile/factory/TaskScreen.tsx`](../factory/TaskScreen.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadConversation.tsx`](ThreadConversation.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TranscriptItems`](#interface-TranscriptItems) | function | ×1 | ×1 | The scrolling items themselves, also for a transcript that is only read (a factory agent's session). | `src/frontend/features/mobile/thread/TranscriptList.tsx:41-121` |
| [`TranscriptList`](#interface-TranscriptList) | function | ×1 | ×1 |  | `src/frontend/features/mobile/thread/TranscriptList.tsx:29-32` |

<a id="interface-TranscriptItems"></a>

**`TranscriptItems`** · `src/frontend/features/mobile/thread/TranscriptList.tsx:41-121` · function · ×1 files · ×1 uses

```tsx
export function TranscriptItems({ items, streaming, isRunning }: TranscriptItemsProps)
```

The scrolling items themselves, also for a transcript that is only read (a factory agent's session).

<a id="interface-TranscriptList"></a>

**`TranscriptList`** · `src/frontend/features/mobile/thread/TranscriptList.tsx:29-32` · function · ×1 files · ×1 uses

```tsx
export function TranscriptList({ threadId }: { threadId: string })
```
