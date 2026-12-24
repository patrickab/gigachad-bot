# `src/frontend/features/threads/useThreadSecrets.ts`

Keeps the list of secrets an agent thread is asking for and sends the user's answers.

Secret requests are held by the app's backend, not by the agent engine, so they are not part of the transcript and need their own read.

Consumes:
- The backend's list of open secret requests for a thread
- The thread socket's notice that secrets changed, and its fresh subscriptions, after which notices may have been missed

Provides:
- The open requests of the current thread, and answering or declining one with the refusal reason passed on

Invariants:
- The answer is only passed on, never stored or shown
- The thread must be held live here, otherwise its change notices do not arrive

Facts:
- Outdated reads are dropped by a generation counter, and the list is keyed by thread, so switching threads never shows the previous one's requests
- A failed read keeps the list read before

## Directory

- [`src/frontend/features/threads/`](../threads.md)

## Imports

- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/mobile/thread/ThreadRequests.tsx`](../mobile/thread/ThreadRequests.tsx.md)
- [`src/frontend/features/pi/ThreadView.tsx`](../pi/ThreadView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useThreadSecrets`](#interface-useThreadSecrets) | function | ×2 | ×2 |  | `src/frontend/features/threads/useThreadSecrets.ts:23-76` |
| [`ThreadSecrets`](#interface-ThreadSecrets) | interface | ×0 | ×0 |  | `src/frontend/features/threads/useThreadSecrets.ts:14-21` |

<a id="interface-useThreadSecrets"></a>

**`useThreadSecrets`** · `src/frontend/features/threads/useThreadSecrets.ts:23-76` · function · ×2 files · ×2 uses

```ts
export function useThreadSecrets(threadId: ThreadId): ThreadSecrets
```

<a id="interface-ThreadSecrets"></a>

**`ThreadSecrets`** · `src/frontend/features/threads/useThreadSecrets.ts:14-21` · interface · ×0 files · ×0 uses

```ts
export interface ThreadSecrets
```
