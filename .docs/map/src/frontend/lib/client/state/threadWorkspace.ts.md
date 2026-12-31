# `src/frontend/lib/client/state/threadWorkspace.ts`

Holds the browser's shared state of threads' work: workspaces, unmerged work, working subagents and reports.

No event tells when a landing, review or preview start progresses, so watched threads' workspaces are polled by one common timer, and the threads due together are read in one request. The other values are plain shared reads that code elsewhere keeps current.

Consumes:
- The thread workspace routes, the batch read included, and the unmerged-threads, subagent and briefings routes

Provides:
- One shared workspace state per thread, polled while at least one caller watches; every new watcher reads at once
- The ids of threads with unmerged work, the ids of threads whose subagents still work, each thread's subagents with their reports, and each thread's briefing
- A fresh check of one thread's unmerged work that falls back to the last answer after 3 s

Invariants:
- A watched thread's resource keeps a subscriber, else invalidating it would forget its value

State:
- One watcher count per watched thread and one timer for all of them, in module memory
- The backend's version of each held state, weakly keyed by the state object

Facts:
- A thread without a value is read by a request of its own; held ones asked for in the same task share one batch request
- A state from an action or a read of its own has no version, so the next batch read sends it again once
- A thread the batch answer lists as late is read by itself; one it lists as failed rejects with a plain error that carries only the text
- A shared batch request is aborted only once all of its reads are
- A watched thread is read every 2 s while a landing, review, review summary, full test run, follow-up or preview start is under way, else every 10 s, also after a failed first read
- A thread read as without a workspace is not polled, so only a new watch notices one created later
- A landed or released workspace is still polled every 10 s, because the next message replaces it
- The briefings and the subagent thread ids have no poll here: the thread change notices and `useSessionStatuses` drive their reads

## Directory

- [`src/frontend/lib/client/state/`](../state.md)

## Imports

- [`src/frontend/lib/client/api/index.ts`](../api/index.ts.md)
- [`src/frontend/lib/client/state/resource.ts`](resource.ts.md)
- [`src/frontend/lib/client/state/resources.ts`](resources.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../domain/threads.ts.md)

## Imported by

- [`src/frontend/lib/client/index.ts`](../index.ts.md)
- [`src/frontend/lib/client/state/threadChanges.ts`](threadChanges.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`briefingsResource`](#interface-briefingsResource) | constant | ×6 | ×8 | The last report of each thread that has one, by its id. | `src/frontend/lib/client/state/threadWorkspace.ts:97-100` |
| [`threadWorkspaceResource`](#interface-threadWorkspaceResource) | constant | ×5 | ×10 | The workspace and preview of each thread, by its id. A thread without a value is read by itself, held ones share a… | `src/frontend/lib/client/state/threadWorkspace.ts:9-14` |
| [`subagentThreadsResource`](#interface-subagentThreadsResource) | constant | ×2 | ×3 | The ids of the threads whose subagents still work. | `src/frontend/lib/client/state/threadWorkspace.ts:79-82` |
| [`unmergedThreadsResource`](#interface-unmergedThreadsResource) | constant | ×2 | ×4 | The ids of the threads whose workspace holds work not merged yet, also once its worktree was released. | `src/frontend/lib/client/state/threadWorkspace.ts:73-76` |
| [`holdsUnmergedWork`](#interface-holdsUnmergedWork) | function | ×1 | ×1 | Whether the thread's workspace holds work not merged yet, read anew. After a failed or slow read the last answer… | `src/frontend/lib/client/state/threadWorkspace.ts:106-109` |
| [`subagentReportResource`](#interface-subagentReportResource) | constant | ×1 | ×1 | The whole report of a completed subagent, by `&lt;thread id>/&lt;subagent id>`. | `src/frontend/lib/client/state/threadWorkspace.ts:91-94` |
| [`threadSubagentsResource`](#interface-threadSubagentsResource) | constant | ×1 | ×1 | The subagents each thread started, by its id. | `src/frontend/lib/client/state/threadWorkspace.ts:85-88` |
| [`watchThreadWorkspace`](#interface-watchThreadWorkspace) | function | ×1 | ×1 | Read the thread's workspace, then poll it while at least one caller watches it; the returned function ends this… | `src/frontend/lib/client/state/threadWorkspace.ts:164-178` |

<a id="interface-briefingsResource"></a>

**`briefingsResource`** · `src/frontend/lib/client/state/threadWorkspace.ts:97-100` · constant · ×6 files · ×8 uses

```ts
export const briefingsResource
```

The last report of each thread that has one, by its id.

<a id="interface-threadWorkspaceResource"></a>

**`threadWorkspaceResource`** · `src/frontend/lib/client/state/threadWorkspace.ts:9-14` · constant · ×5 files · ×10 uses

```ts
export const threadWorkspaceResource: ResourceFamily<ThreadWorkspaceState>
```

The workspace and preview of each thread, by its id. A thread without a value is read by itself, held ones share a request.

<a id="interface-subagentThreadsResource"></a>

**`subagentThreadsResource`** · `src/frontend/lib/client/state/threadWorkspace.ts:79-82` · constant · ×2 files · ×3 uses

```ts
export const subagentThreadsResource
```

The ids of the threads whose subagents still work.

<a id="interface-unmergedThreadsResource"></a>

**`unmergedThreadsResource`** · `src/frontend/lib/client/state/threadWorkspace.ts:73-76` · constant · ×2 files · ×4 uses

```ts
export const unmergedThreadsResource
```

The ids of the threads whose workspace holds work not merged yet, also once its worktree was released.

<a id="interface-holdsUnmergedWork"></a>

**`holdsUnmergedWork`** · `src/frontend/lib/client/state/threadWorkspace.ts:106-109` · function · ×1 files · ×1 uses

```ts
export async function holdsUnmergedWork(threadId: string): Promise<boolean>
```

Whether the thread's workspace holds work not merged yet, read anew. After a failed or slow read the last answer counts, false without one.

<a id="interface-subagentReportResource"></a>

**`subagentReportResource`** · `src/frontend/lib/client/state/threadWorkspace.ts:91-94` · constant · ×1 files · ×1 uses

```ts
export const subagentReportResource
```

The whole report of a completed subagent, by `<thread id>/<subagent id>`.

<a id="interface-threadSubagentsResource"></a>

**`threadSubagentsResource`** · `src/frontend/lib/client/state/threadWorkspace.ts:85-88` · constant · ×1 files · ×1 uses

```ts
export const threadSubagentsResource
```

The subagents each thread started, by its id.

<a id="interface-watchThreadWorkspace"></a>

**`watchThreadWorkspace`** · `src/frontend/lib/client/state/threadWorkspace.ts:164-178` · function · ×1 files · ×1 uses

```ts
export function watchThreadWorkspace(threadId: string): () => void
```

Read the thread's workspace, then poll it while at least one caller watches it; the returned function ends this caller's watch.
