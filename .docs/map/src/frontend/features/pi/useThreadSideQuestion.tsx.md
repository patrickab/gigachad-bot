# `src/frontend/features/pi/useThreadSideQuestion.tsx`

Handles `/btw` side questions: asks them on a hidden copy of the thread, so the main conversation stays untouched.

A user can ask something on the side while an agent works. Each question forks the thread at its latest checkpoint, or gets a new thread in the same folder while there is no checkpoint, and is answered there; follow-ups go to the same fork, and a panel tab shows the answers.

Consumes:
- The backend's side-question forks, which no thread list shows
- The live transcript of every fork
- Whether the view's reads are due: in a view held back until its first paint the read of the existing side questions waits

Provides:
- A handler for `/btw <question>` and its images that ignores any other text and rejects when the question did not reach its fork
- The side-question panel, null while there is no side question and no read error

Invariants:
- The original thread is never written to

State:
- Questions and answers live in the forks on the backend, so the panel survives a reload
- Only in this view, lost on reload: the question just asked, failed actions and the read error

Facts:
- An undelivered question is not listed in the panel: the composer takes the message back, and a fork already made is deleted because a resend makes its own
- Dismissing deletes the fork; cancel interrupts it and keeps it
- Follow-ups typed in the panel carry no images, and their failure shows in the panel
- A failed read of the existing side questions shows in the panel until dismissed; new questions still work
- A read that answers late keeps the forks made while it ran

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/contexts/FirstPaintContext.tsx`](../../contexts/FirstPaintContext.tsx.md)
- [`src/frontend/features/editor/FilePanel.tsx`](../editor/FilePanel.tsx.md)
- [`src/frontend/features/pi/BtwPanel.tsx`](BtwPanel.tsx.md)
- [`src/frontend/features/pi/btw.ts`](btw.ts.md)
- [`src/frontend/features/threads/useThread.ts`](../threads/useThread.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/PiTab.tsx`](PiTab.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useThreadSideQuestion`](#interface-useThreadSideQuestion) | function | ×1 | ×1 |  | `src/frontend/features/pi/useThreadSideQuestion.tsx:46-122` |
| [`ThreadSideQuestion`](#interface-ThreadSideQuestion) | interface | ×0 | ×0 |  | `src/frontend/features/pi/useThreadSideQuestion.tsx:17-22` |

<a id="interface-useThreadSideQuestion"></a>

**`useThreadSideQuestion`** · `src/frontend/features/pi/useThreadSideQuestion.tsx:46-122` · function · ×1 files · ×1 uses

```tsx
export function useThreadSideQuestion(threadId: string): ThreadSideQuestion
```

<a id="interface-ThreadSideQuestion"></a>

**`ThreadSideQuestion`** · `src/frontend/features/pi/useThreadSideQuestion.tsx:17-22` · interface · ×0 files · ×0 uses

```tsx
export interface ThreadSideQuestion
```
