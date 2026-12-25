# `src/frontend/features/pi/ThreadAsk.tsx`

A question about a passage, answered at the passage: by a hidden fork of the thread, as `/btw` does, so the thread is…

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

- [`src/frontend/features/pi/ThreadView.tsx`](ThreadView.tsx.md)
- [`src/frontend/features/workbench/Workbench.tsx`](../workbench/Workbench.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ThreadAsk`](#interface-ThreadAsk) | function | ×2 | ×2 | `threadId` answers the thread to fork, which a document's chat may have to open first. | `src/frontend/features/pi/ThreadAsk.tsx:20-86` |

<a id="interface-ThreadAsk"></a>

**`ThreadAsk`** · `src/frontend/features/pi/ThreadAsk.tsx:20-86` · function · ×2 files · ×2 uses

```tsx
export function ThreadAsk({ passage, isHidden, onClose, threadId }: AskProps & { threadId: () => Promise<string> })
```

`threadId` answers the thread to fork, which a document's chat may have to open first.
