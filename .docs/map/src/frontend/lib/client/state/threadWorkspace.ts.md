# `src/frontend/lib/client/state/threadWorkspace.ts`

Shares and polls the state of an agent thread's code workspace and preview while a view watches it.

No event tells when a landing, review or preview start progresses, so the state is polled. All views of a thread share one read and one poll.

Consumes:
- The thread workspace route

Provides:
- One shared workspace state per thread, which a mutation's answer can replace
- A poll that runs while at least one caller watches, and begins with a read whatever is held

Invariants:
- Polling needs a loaded value: after a failed first read nothing is scheduled until a read succeeds

State:
- One poll with its watcher count per watched thread, in module memory

Facts:
- The poll runs every 2 s while a landing, review, follow-up or preview start is under way, else every 10 s
- A thread without a workspace is read when a watch starts, but not polled
- A landed or released workspace is still polled, because the next message replaces it; a landed one also for its full check run
- Visibility is not considered here: the React binding stops watching while the page is hidden or the tab is behind another

## Directory

- [`src/frontend/lib/client/state/`](../state.md)

## Imports

- [`src/frontend/lib/client/api/index.ts`](../api/index.ts.md)
- [`src/frontend/lib/client/state/resource.ts`](resource.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../domain/threads.ts.md)

## Imported by

- [`src/frontend/lib/client/index.ts`](../index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`threadWorkspaceResource`](#interface-threadWorkspaceResource) | function | ×3 | ×4 |  | `src/frontend/lib/client/state/threadWorkspace.ts:17-19` |
| [`watchThreadWorkspace`](#interface-watchThreadWorkspace) | function | ×1 | ×1 | Read the thread's workspace, then poll it while at least one caller watches it; the returned function ends this… | `src/frontend/lib/client/state/threadWorkspace.ts:55-68` |

<a id="interface-threadWorkspaceResource"></a>

**`threadWorkspaceResource`** · `src/frontend/lib/client/state/threadWorkspace.ts:17-19` · function · ×3 files · ×4 uses

```ts
export function threadWorkspaceResource(threadId: string): Resource<ThreadWorkspaceState>
```

<a id="interface-watchThreadWorkspace"></a>

**`watchThreadWorkspace`** · `src/frontend/lib/client/state/threadWorkspace.ts:55-68` · function · ×1 files · ×1 uses

```ts
export function watchThreadWorkspace(threadId: string): () => void
```

Read the thread's workspace, then poll it while at least one caller watches it; the returned function ends this caller's watch.
