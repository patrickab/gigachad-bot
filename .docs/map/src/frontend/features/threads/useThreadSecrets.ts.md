# `src/frontend/features/threads/useThreadSecrets.ts`

Keeps the list of secrets an agent thread is asking for and sends the user's answers.

Secret requests are held by the app's backend, not by the agent engine, so they are not part of the transcript and need their own read.

Consumes:
- The backend's list of open secret requests for a thread
- The thread socket's notice that secrets changed, and every subscription of the thread, before which notices may have been missed
- Whether the view's reads are due: in a view held back until its first paint, reading, listening and holding the thread wait

Provides:
- The open requests of the current thread and why the last read failed
- Answering a request, approving it with a passkey or declining it, with the refusal reason passed on by rejecting; each success reads the list again

Invariants:
- The answer is only passed on, never stored or shown
- The thread must be held live here, otherwise its change notices do not arrive

Facts:
- The read on mount is needed beside the read on subscribe: a view of a thread another view already holds gets no subscribe signal, so a first subscription reads twice
- Outdated reads are dropped by a generation counter, and the list is keyed by thread, so switching threads never shows the previous one's requests
- A failed read keeps the list read before

## Directory

- [`src/frontend/features/threads/`](../threads.md)

## Imports

- [`src/frontend/contexts/FirstPaintContext.tsx`](../../contexts/FirstPaintContext.tsx.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/mobile/thread/ThreadRequests.tsx`](../mobile/thread/ThreadRequests.tsx.md)
- [`src/frontend/features/pi/ThreadView.tsx`](../pi/ThreadView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useThreadSecrets`](#interface-useThreadSecrets) | function | ×2 | ×2 |  | `src/frontend/features/threads/useThreadSecrets.ts:20-83` |
| [`ThreadSecrets`](#interface-ThreadSecrets) | interface | ×0 | ×0 |  | `src/frontend/features/threads/useThreadSecrets.ts:10-18` |

<a id="interface-useThreadSecrets"></a>

**`useThreadSecrets`** · `src/frontend/features/threads/useThreadSecrets.ts:20-83` · function · ×2 files · ×2 uses

```ts
export function useThreadSecrets(threadId: ThreadId): ThreadSecrets
```

<a id="interface-ThreadSecrets"></a>

**`ThreadSecrets`** · `src/frontend/features/threads/useThreadSecrets.ts:10-18` · interface · ×0 files · ×0 uses

```ts
export interface ThreadSecrets
```
