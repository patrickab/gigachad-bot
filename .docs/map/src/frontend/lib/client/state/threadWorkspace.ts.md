# `src/frontend/lib/client/state/threadWorkspace.ts`

Holds the browser's shared state of threads' work: workspaces, unmerged work, working subagents and reports.

No event tells when a landing, review or preview start progresses, so a watched thread's workspace is polled, one poll for all its views. The other values are plain shared reads that their users refresh.

Consumes:
- The thread workspace, unmerged-threads, subagent-threads and briefings routes

Provides:
- One shared workspace state per thread, polled while at least one caller watches; every new watcher reads at once
- The ids of threads with unmerged work, the ids of threads whose subagents still work, and each thread's briefing
- A fresh check of one thread's unmerged work that falls back to the last answer after 3 s

State:
- One poll with its watcher count per watched thread, in module memory

Facts:
- The subagents value holds ids only and has no poll here: `useSessionStatuses` loads it every 10 s
- The workspace poll runs every 2 s while a landing, review, review summary, full test run, follow-up or preview start is under way, else every 10 s, also after a failed first read
- A thread read as without a workspace is not polled, so only a new watch notices one created later
- A landed or released workspace is still polled every 10 s, because the next message replaces it
- An unchanged answer notifies nobody, so the poll schedules its next read itself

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
| [`briefingsResource`](#interface-briefingsResource) | constant | ×5 | ×6 | The last report of each thread that has one, by its id. | `src/frontend/lib/client/state/threadWorkspace.ts:42-45` |
| [`threadWorkspaceResource`](#interface-threadWorkspaceResource) | constant | ×5 | ×10 | The workspace and preview of each thread, by its id. | `src/frontend/lib/client/state/threadWorkspace.ts:12-15` |
| [`subagentThreadsResource`](#interface-subagentThreadsResource) | constant | ×2 | ×3 | The ids of the threads whose subagents still work. | `src/frontend/lib/client/state/threadWorkspace.ts:24-27` |
| [`unmergedThreadsResource`](#interface-unmergedThreadsResource) | constant | ×2 | ×4 | The ids of the threads whose workspace holds work not merged yet, also once its worktree was released. | `src/frontend/lib/client/state/threadWorkspace.ts:18-21` |
| [`holdsUnmergedWork`](#interface-holdsUnmergedWork) | function | ×1 | ×1 | Whether the thread's workspace holds work not merged yet, read anew. After a failed or slow read the last answer… | `src/frontend/lib/client/state/threadWorkspace.ts:51-54` |
| [`subagentReportResource`](#interface-subagentReportResource) | constant | ×1 | ×1 | The whole report of a completed subagent, by `&lt;thread id>/&lt;subagent id>`. | `src/frontend/lib/client/state/threadWorkspace.ts:36-39` |
| [`threadSubagentsResource`](#interface-threadSubagentsResource) | constant | ×1 | ×1 | The subagents each thread started, by its id. | `src/frontend/lib/client/state/threadWorkspace.ts:30-33` |
| [`watchThreadWorkspace`](#interface-watchThreadWorkspace) | function | ×1 | ×1 | Read the thread's workspace, then poll it while at least one caller watches it; the returned function ends this… | `src/frontend/lib/client/state/threadWorkspace.ts:95-112` |

<a id="interface-briefingsResource"></a>

**`briefingsResource`** · `src/frontend/lib/client/state/threadWorkspace.ts:42-45` · constant · ×5 files · ×6 uses

```ts
export const briefingsResource
```

The last report of each thread that has one, by its id.

<a id="interface-threadWorkspaceResource"></a>

**`threadWorkspaceResource`** · `src/frontend/lib/client/state/threadWorkspace.ts:12-15` · constant · ×5 files · ×10 uses

```ts
export const threadWorkspaceResource
```

The workspace and preview of each thread, by its id.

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

**`holdsUnmergedWork`** · `src/frontend/lib/client/state/threadWorkspace.ts:51-54` · function · ×1 files · ×1 uses

```ts
export async function holdsUnmergedWork(threadId: string): Promise<boolean>
```

Whether the thread's workspace holds work not merged yet, read anew. After a failed or slow read the last answer counts, false without one.

<a id="interface-subagentReportResource"></a>

**`subagentReportResource`** · `src/frontend/lib/client/state/threadWorkspace.ts:36-39` · constant · ×1 files · ×1 uses

```ts
export const subagentReportResource
```

The whole report of a completed subagent, by `<thread id>/<subagent id>`.

<a id="interface-threadSubagentsResource"></a>

**`threadSubagentsResource`** · `src/frontend/lib/client/state/threadWorkspace.ts:30-33` · constant · ×1 files · ×1 uses

```ts
export const threadSubagentsResource
```

The subagents each thread started, by its id.

<a id="interface-watchThreadWorkspace"></a>

**`watchThreadWorkspace`** · `src/frontend/lib/client/state/threadWorkspace.ts:95-112` · function · ×1 files · ×1 uses

```ts
export function watchThreadWorkspace(threadId: string): () => void
```

Read the thread's workspace, then poll it while at least one caller watches it; the returned function ends this caller's watch.
