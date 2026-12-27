# `src/frontend/features/pi/ThreadAsk.tsx`

A question about a passage, answered at the passage: by a hidden thread of its own (`open`), so the chat is untouched.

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
- [`src/frontend/features/workbench/Workbench.tsx`](../workbench/Workbench.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ThreadAsk`](#interface-ThreadAsk) | function | ×4 | ×4 |  | `src/frontend/features/pi/ThreadAsk.tsx:23-89` |
| [`forkOf`](#interface-forkOf) | constant | ×3 | ×3 | Forks the chat `threadId` answers, which a document's may have to open first. | `src/frontend/features/pi/ThreadAsk.tsx:21` |

<a id="interface-ThreadAsk"></a>

**`ThreadAsk`** · `src/frontend/features/pi/ThreadAsk.tsx:23-89` · function · ×4 files · ×4 uses

```tsx
export function ThreadAsk({ passage, isHidden, onClose, open }: AskProps & { open: () => Promise<ThreadSummary> })
```

<a id="interface-forkOf"></a>

**`forkOf`** · `src/frontend/features/pi/ThreadAsk.tsx:21` · constant · ×3 files · ×3 uses

```tsx
export const forkOf
```

Forks the chat `threadId` answers, which a document's may have to open first.
