# `src/frontend/features/mobile/thread/TranscriptList.tsx`

The scrolling transcript of an agent thread on the phone, kept smooth for thousands of items.

It shows a live thread, and also a transcript that is only read, such as a factory agent's session.

Consumes:
- The live transcript of the thread: finished items, the one being streamed and the run status
- The grouping of items into rows, which joins consecutive tool calls and thoughts into one

Provides:
- At the bottom: follows new content and shows the newest 200 items
- Scrolled up: the first shown item is held, and a button leads to the latest
- Earlier items are shown a page at a time, by scrolling near the top or by the button, keeping the reader's place
- On a live thread the rest of the transcript is read in the background

Invariants:
- The hold is released only on a return to the bottom, not on any scroll event there: grouped steps can make a page shorter than the screen, and "Show earlier" would undo itself

State:
- Index of the first shown item once the reader scrolled up or asked for earlier ones; null while the newest page is followed

Facts:
- The page size counts items, not rows
- Off-screen rows skip layout and paint through `content-visibility` instead of a virtualization library
- The scroll height before earlier items are added must be recorded first, else the view jumps
- A resize observer keeps a following reader at the bottom, as rows get their real height only once drawn and the keyboard shrinks the view

## Directory

- [`src/frontend/features/mobile/thread/`](../thread.md)

## Imports

- [`src/frontend/components/content/VisualActions.tsx`](../../../components/content/VisualActions.tsx.md)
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
| [`TranscriptItems`](#interface-TranscriptItems) | function | ×1 | ×1 | The scrolling items themselves, also for a transcript that is only read (a factory agent's session). | `src/frontend/features/mobile/thread/TranscriptList.tsx:57-193` |
| [`TranscriptList`](#interface-TranscriptList) | function | ×1 | ×1 |  | `src/frontend/features/mobile/thread/TranscriptList.tsx:35-46` |

<a id="interface-TranscriptItems"></a>

**`TranscriptItems`** · `src/frontend/features/mobile/thread/TranscriptList.tsx:57-193` · function · ×1 files · ×1 uses

```tsx
export function TranscriptItems({ items, streaming, isRunning, onLoadEarlier }: TranscriptItemsProps)
```

The scrolling items themselves, also for a transcript that is only read (a factory agent's session).

<a id="interface-TranscriptList"></a>

**`TranscriptList`** · `src/frontend/features/mobile/thread/TranscriptList.tsx:35-46` · function · ×1 files · ×1 uses

```tsx
export function TranscriptList({ threadId }: { threadId: string })
```
