# `src/frontend/features/threads/useRejections.ts`

Closing decisions without an answer: one leaves its list at once and comes back with the reason when that is refused.

## Directory

- [`src/frontend/features/threads/`](../threads.md)

## Imports

- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/mobile/thread/ThreadBriefing.tsx`](../mobile/thread/ThreadBriefing.tsx.md)
- [`src/frontend/features/pi/session-page/SessionOverview.tsx`](../pi/session-page/SessionOverview.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useRejections`](#interface-useRejections) | function | ×2 | ×2 | Held by the list of a thread's decisions, so that it knows when none is left. | `src/frontend/features/threads/useRejections.ts:11-32` |

<a id="interface-useRejections"></a>

**`useRejections`** · `src/frontend/features/threads/useRejections.ts:11-32` · function · ×2 files · ×2 uses

```ts
export function useRejections(threadId: string)
```

Held by the list of a thread's decisions, so that it knows when none is left.
