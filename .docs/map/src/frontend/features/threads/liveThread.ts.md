# `src/frontend/features/threads/liveThread.ts`

One agent thread's live state on the shared socket (`threadSocket.ts`): summary, transcript, context usage, connection.

## Directory

- [`src/frontend/features/threads/`](../threads.md)

## Imports

- [`src/frontend/features/threads/threadSocket.ts`](threadSocket.ts.md)
- [`src/frontend/features/threads/transcript.ts`](transcript.ts.md)
- [`src/frontend/features/threads/types.ts`](types.ts.md)
- [`src/frontend/lib/backend/api/index.ts`](../../lib/backend/api/index.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)
- [`src/frontend/lib/store.ts`](../../lib/store.ts.md)

## Imported by

- [`src/frontend/features/pi/PiTab.tsx`](../pi/PiTab.tsx.md)
- [`src/frontend/features/pi/ThreadView.tsx`](../pi/ThreadView.tsx.md)
- [`src/frontend/features/pi/openFile.tsx`](../pi/openFile.tsx.md)
- [`src/frontend/features/pi/searchFocus.ts`](../pi/searchFocus.ts.md)
- [`src/frontend/features/pi/useThreadFactory.tsx`](../pi/useThreadFactory.tsx.md)
- [`src/frontend/features/pi/useThreadRoster.tsx`](../pi/useThreadRoster.tsx.md)
- [`src/frontend/features/pi/useThreadSideQuestion.tsx`](../pi/useThreadSideQuestion.tsx.md)
- [`src/frontend/features/pi/useThreadTurnActions.ts`](../pi/useThreadTurnActions.ts.md)
- [`src/frontend/features/threads/threadUsage.ts`](threadUsage.ts.md)
- [`src/frontend/features/threads/useThread.ts`](useThread.ts.md)
- [`src/frontend/features/threads/useThreadFollowUps.ts`](useThreadFollowUps.ts.md)
- [`src/frontend/features/threads/useThreadSecrets.ts`](useThreadSecrets.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`liveThread`](#interface-liveThread) | function | ×8 | ×9 | The thread's live state, shared by every view of it. | `src/frontend/features/threads/liveThread.ts:49-56` |
| [`LiveThreadState`](#interface-LiveThreadState) | interface | ×6 | ×16 |  | `src/frontend/features/threads/liveThread.ts:22-31` |
| [`LiveThread`](#interface-LiveThread) | interface | ×1 | ×1 |  | `src/frontend/features/threads/liveThread.ts:33-39` |

<a id="interface-liveThread"></a>

**`liveThread`** · `src/frontend/features/threads/liveThread.ts:49-56` · function · ×8 files · ×9 uses

```ts
export function liveThread(threadId: string): LiveThread
```

The thread's live state, shared by every view of it.

<a id="interface-LiveThreadState"></a>

**`LiveThreadState`** · `src/frontend/features/threads/liveThread.ts:22-31` · interface · ×6 files · ×16 uses

```ts
export interface LiveThreadState
```

<a id="interface-LiveThread"></a>

**`LiveThread`** · `src/frontend/features/threads/liveThread.ts:33-39` · interface · ×1 files · ×1 uses

```ts
export interface LiveThread
```
