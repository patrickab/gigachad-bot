# `src/frontend/features/threads/sessionNews.ts`

Watches the user's sessions, also while the page is hidden, and tells what became of their runs and merges.

## Directory

- [`src/frontend/features/threads/`](../threads.md)

## Imports

- [`src/frontend/features/threads/mergeSteps.ts`](mergeSteps.ts.md)
- [`src/frontend/features/threads/notificationRules.ts`](notificationRules.ts.md)
- [`src/frontend/features/threads/ownInterrupts.ts`](ownInterrupts.ts.md)
- [`src/frontend/features/threads/threadWorkspace.ts`](threadWorkspace.ts.md)
- [`src/frontend/features/threads/useSupervisedWork.ts`](useSupervisedWork.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)

## Imported by

- [`src/frontend/features/threads/notifications.ts`](notifications.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`watchSessionNews`](#interface-watchSessionNews) | function | ×1 | ×1 | Tell `listener` what happens to the sessions; returns the stop. | `src/frontend/features/threads/sessionNews.ts:41-105` |

<a id="interface-watchSessionNews"></a>

**`watchSessionNews`** · `src/frontend/features/threads/sessionNews.ts:41-105` · function · ×1 files · ×1 uses

```ts
export function watchSessionNews({ onNews, onThreads }: SessionNewsListener): () => void
```

Tell `listener` what happens to the sessions; returns the stop.
