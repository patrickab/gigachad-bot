# `src/frontend/lib/client/state/threadWorkspace.ts`

Shares and polls the state of an agent thread's code workspace and preview while a view watches it.

No event tells when a landing, review or preview start progresses, so the state is polled. All views of a thread share one read and one poll; the ids of threads with unmerged work are a second shared value.

Consumes:
- The thread workspace route and the unmerged-threads route

Provides:
- One shared workspace state per thread, which a mutation's answer can replace
- A poll that runs while at least one caller watches; every new watcher reads at once
- The ids of threads with unmerged work and of threads whose subagents still work, and a fresh check of one thread's unmerged work that falls back to the last answer after 3 s

Invariants:
- The poll waits for a read under way and aborts it only when it is older than the hung-request bound, or on a slow host no answer would ever arrive

State:
- One poll with its watcher count per watched thread, in module memory

Facts:
- The poll is per thread, one request each: every 2 s while a landing, review, review summary, full test run, follow-up or preview start is under way, else every 10 s, also after a failed first read
- A thread without a workspace is read when a watch starts, but not polled, so only a new watch notices one created later
- A landed or released workspace is still polled every 10 s, because the next message replaces it
- An unchanged answer notifies nobody, so the poll schedules its next read itself
- Visibility is not considered here: the React binding stops watching while the page is hidden or the tab is behind another

## Directory

- [`src/frontend/lib/client/state/`](../state.md)

## Imports

- [`src/frontend/lib/client/api/index.ts`](../api/index.ts.md)
- [`src/frontend/lib/client/state/resource.ts`](resource.ts.md)
- [`src/frontend/lib/client/state/resources.ts`](resources.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../domain/threads.ts.md)

## Imported by

- [`src/frontend/lib/client/index.ts`](../index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`threadWorkspaceResource`](#interface-threadWorkspaceResource) | constant | ×5 | ×10 | The workspace and preview of each thread, by its id. | `src/frontend/lib/client/state/threadWorkspace.ts:12-15` |
| [`briefingsResource`](#interface-briefingsResource) | constant | ×2 | ×3 | The last report of each thread that has one, by its id. | `src/frontend/lib/client/state/threadWorkspace.ts:30-33` |
| [`subagentThreadsResource`](#interface-subagentThreadsResource) | constant | ×2 | ×3 | The ids of the threads whose subagents still work. | `src/frontend/lib/client/state/threadWorkspace.ts:24-27` |
| [`unmergedThreadsResource`](#interface-unmergedThreadsResource) | constant | ×2 | ×4 | The ids of the threads whose workspace holds work not merged yet, also once its worktree was released. | `src/frontend/lib/client/state/threadWorkspace.ts:18-21` |
| [`holdsUnmergedWork`](#interface-holdsUnmergedWork) | function | ×1 | ×1 | Whether the thread's workspace holds work not merged yet, read anew. After a failed or slow read the last answer… | `src/frontend/lib/client/state/threadWorkspace.ts:39-42` |
| [`watchThreadWorkspace`](#interface-watchThreadWorkspace) | function | ×1 | ×1 | Read the thread's workspace, then poll it while at least one caller watches it; the returned function ends this… | `src/frontend/lib/client/state/threadWorkspace.ts:83-100` |

<a id="interface-threadWorkspaceResource"></a>

**`threadWorkspaceResource`** · `src/frontend/lib/client/state/threadWorkspace.ts:12-15` · constant · ×5 files · ×10 uses

```ts
export const threadWorkspaceResource
```

The workspace and preview of each thread, by its id.

<a id="interface-briefingsResource"></a>

**`briefingsResource`** · `src/frontend/lib/client/state/threadWorkspace.ts:30-33` · constant · ×2 files · ×3 uses

```ts
export const briefingsResource
```

The last report of each thread that has one, by its id.

<a id="interface-subagentThreadsResource"></a>

**`subagentThreadsResource`** · `src/frontend/lib/client/state/threadWorkspace.ts:24-27` · constant · ×2 files · ×3 uses

```ts
export const subagentThreadsResource
```

The ids of the threads whose subagents still work.

<a id="interface-unmergedThreadsResource"></a>

**`unmergedThreadsResource`** · `src/frontend/lib/client/state/threadWorkspace.ts:18-21` · constant · ×2 files · ×4 uses

```ts
export const unmergedThreadsResource
```

The ids of the threads whose workspace holds work not merged yet, also once its worktree was released.

<a id="interface-holdsUnmergedWork"></a>

**`holdsUnmergedWork`** · `src/frontend/lib/client/state/threadWorkspace.ts:39-42` · function · ×1 files · ×1 uses

```ts
export async function holdsUnmergedWork(threadId: string): Promise<boolean>
```

Whether the thread's workspace holds work not merged yet, read anew. After a failed or slow read the last answer counts, false without one.

<a id="interface-watchThreadWorkspace"></a>

**`watchThreadWorkspace`** · `src/frontend/lib/client/state/threadWorkspace.ts:83-100` · function · ×1 files · ×1 uses

```ts
export function watchThreadWorkspace(threadId: string): () => void
```

Read the thread's workspace, then poll it while at least one caller watches it; the returned function ends this caller's watch.
