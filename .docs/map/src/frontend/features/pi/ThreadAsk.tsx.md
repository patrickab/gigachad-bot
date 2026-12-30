# `src/frontend/features/pi/ThreadAsk.tsx`

Answers a question about a selected passage beside it, through a hidden thread that leaves the chat alone.

Consumes:
- A caller's way to make that thread; forking a chat through the side question endpoint is provided here
- The data layer's send, interrupt, delete and live state of a thread, and the passage's ask card

Provides:
- The ask card for a passage, with follow-up questions and stop

Invariants:
- All questions of one card go to one thread, made on the first question and deleted when the card closes or unmounts

Facts:
- A failed delete stays unshown, as the thread left behind is in no thread list
- A failure of the first question drops the thread, so the next try makes a new one
- Only the first question carries the quoted passage with its page and lines
- The answer shown is picked by the number of questions asked, because the transcript lags behind a new question

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/content/passages/PassageCards.tsx`](../../components/content/passages/PassageCards.tsx.md)
- [`src/frontend/components/content/passages/Passages.tsx`](../../components/content/passages/Passages.tsx.md)
- [`src/frontend/features/pi/btw.ts`](btw.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/factory/TaskView.tsx`](../factory/TaskView.tsx.md)
- [`src/frontend/features/pi/ThreadView.tsx`](ThreadView.tsx.md)
- [`src/frontend/features/pi/factory/ThreadItemPage.tsx`](factory/ThreadItemPage.tsx.md)
- [`src/frontend/features/workbench/MarkdownWorkbench.tsx`](../workbench/MarkdownWorkbench.tsx.md)
- [`src/frontend/features/workbench/Workbench.tsx`](../workbench/Workbench.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ThreadAsk`](#interface-ThreadAsk) | function | ×5 | ×5 | Every question goes to the one thread `open` makes, which is deleted once the card closes. | `src/frontend/features/pi/ThreadAsk.tsx:22-88` |
| [`forkOf`](#interface-forkOf) | constant | ×4 | ×4 | An `open` for `ThreadAsk` that forks the chat `threadId` names. | `src/frontend/features/pi/ThreadAsk.tsx:19` |

<a id="interface-ThreadAsk"></a>

**`ThreadAsk`** · `src/frontend/features/pi/ThreadAsk.tsx:22-88` · function · ×5 files · ×5 uses

```tsx
export function ThreadAsk({ passage, isHidden, onClose, open }: AskProps & { open: () => Promise<ThreadSummary> })
```

Every question goes to the one thread `open` makes, which is deleted once the card closes.

<a id="interface-forkOf"></a>

**`forkOf`** · `src/frontend/features/pi/ThreadAsk.tsx:19` · constant · ×4 files · ×4 uses

```tsx
export const forkOf
```

An `open` for `ThreadAsk` that forks the chat `threadId` names.
