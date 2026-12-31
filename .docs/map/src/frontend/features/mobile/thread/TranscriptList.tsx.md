# `src/frontend/features/mobile/thread/TranscriptList.tsx`

The scrolling transcript of an agent thread on the phone, kept smooth for thousands of items

Consumes:
- The live transcript of the thread: finished items, the one being streamed and the run status
- The grouping of items into rows, which joins consecutive tool calls and thoughts into one

Provides:
- At the bottom: follows new content and shows the newest 200 items
- Draws first the newest rows that fill the screen, then the rows above them a few per step
- Scrolled up: the first shown item is held, and a button leads to the latest
- Earlier items are shown a page at a time, by scrolling near the top or by the button, keeping the reader's place
- On a live thread the rest of the transcript is read in the background

Invariants:
- The hold is released only on a return to the bottom, not on each scroll event there: grouped steps can make a page shorter than the screen, and "Show earlier" would undo itself
- The row components are memoized and, once the page is drawn whole, off-screen rows use `content-visibility: auto`, so a delta re-renders only the streaming row's content
- Until the page is drawn whole no row skips rendering off screen, which would hide the real height that tells whether the screen is full, and no "Show earlier" button stands above

State:
- Index of the first shown item once the reader scrolled up or asked for earlier ones; null while the newest page is followed
- Key of the first drawn row: a key, since items may arrive at both ends while the page is being completed

Facts:
- The page size counts items, not rows
- Earlier pages shown later are drawn at once, only the first page comes in steps
- While the screen is not full the next step is drawn before the paint, after that one per two animation frames
- A step drawn while the reader has just begun to scroll up stops the following, else every step would pull them back to the end
- The place before rows are added above is measured from the content's end, else the view jumps
- A resize observer keeps a following reader at the bottom, as rows get their real height only once drawn and the keyboard shrinks the view

## Directory

- [`src/frontend/features/mobile/thread/`](../thread.md)

## Imports

- [`src/frontend/components/content/VisualActions.tsx`](../../../components/content/VisualActions.tsx.md)
- [`src/frontend/components/ui/StatusDot.tsx`](../../../components/ui/StatusDot.tsx.md)
- [`src/frontend/features/mobile/thread/ImageViewer.tsx`](ImageViewer.tsx.md)
- [`src/frontend/features/mobile/thread/transcriptParts.tsx`](transcriptParts.tsx.md)
- [`src/frontend/features/mobile/thread/transcriptRows.ts`](transcriptRows.ts.md)
- [`src/frontend/features/mobile/useFollowBottom.ts`](../useFollowBottom.ts.md)
- [`src/frontend/features/threads/useThread.ts`](../../threads/useThread.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/mobile/factory/TaskScreen.tsx`](../factory/TaskScreen.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadConversation.tsx`](ThreadConversation.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TranscriptItems`](#interface-TranscriptItems) | function | ×1 | ×1 |  | `src/frontend/features/mobile/thread/TranscriptList.tsx:56-219` |
| [`TranscriptList`](#interface-TranscriptList) | function | ×1 | ×1 |  | `src/frontend/features/mobile/thread/TranscriptList.tsx:33-46` |

<a id="interface-TranscriptItems"></a>

**`TranscriptItems`** · `src/frontend/features/mobile/thread/TranscriptList.tsx:56-219` · function · ×1 files · ×1 uses

```tsx
export function TranscriptItems({ items, streaming, isRunning, onLoadEarlier }: TranscriptItemsProps)
```

<a id="interface-TranscriptList"></a>

**`TranscriptList`** · `src/frontend/features/mobile/thread/TranscriptList.tsx:33-46` · function · ×1 files · ×1 uses

```tsx
export function TranscriptList({ threadId }: { threadId: string })
```
