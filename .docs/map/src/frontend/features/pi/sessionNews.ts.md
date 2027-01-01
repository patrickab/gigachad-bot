# `src/frontend/features/pi/sessionNews.ts`

Watches the user's sessions, also while the page is hidden, and tells what became of their runs and merges.

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/features/pi/notificationRules.ts`](notificationRules.ts.md)
- [`src/frontend/features/threads/mergeSteps.ts`](../threads/mergeSteps.ts.md)
- [`src/frontend/features/threads/ownInterrupts.ts`](../threads/ownInterrupts.ts.md)
- [`src/frontend/features/threads/threadWorkspace.ts`](../threads/threadWorkspace.ts.md)
- [`src/frontend/features/threads/useSupervisedWork.ts`](../threads/useSupervisedWork.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)

## Imported by

- [`src/frontend/features/pi/notifications.ts`](notifications.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`watchSessionNews`](#interface-watchSessionNews) | function | ×1 | ×1 | Tell `listener` what happens to the sessions; returns the stop. | `src/frontend/features/pi/sessionNews.ts:41-105` |

<a id="interface-watchSessionNews"></a>

**`watchSessionNews`** · `src/frontend/features/pi/sessionNews.ts:41-105` · function · ×1 files · ×1 uses

```ts
export function watchSessionNews({ onNews, onThreads }: SessionNewsListener): () => void
```

Tell `listener` what happens to the sessions; returns the stop.
