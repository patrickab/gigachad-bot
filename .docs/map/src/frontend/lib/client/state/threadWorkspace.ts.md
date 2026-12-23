# `src/frontend/lib/client/state/threadWorkspace.ts`

A thread's factory workspace and its preview (contract thread-workspaces) as one shared resource per thread.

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
| [`threadWorkspaceResource`](#interface-threadWorkspaceResource) | function | ×3 | ×4 |  | `src/frontend/lib/client/state/threadWorkspace.ts:16-18` |
| [`watchThreadWorkspace`](#interface-watchThreadWorkspace) | function | ×1 | ×1 | Poll the thread's workspace while at least one caller watches it; the returned function ends this caller's watch. | `src/frontend/lib/client/state/threadWorkspace.ts:52-65` |

<a id="interface-threadWorkspaceResource"></a>

**`threadWorkspaceResource`** · `src/frontend/lib/client/state/threadWorkspace.ts:16-18` · function · ×3 files · ×4 uses

```ts
export function threadWorkspaceResource(threadId: string): Resource<ThreadWorkspaceState>
```

<a id="interface-watchThreadWorkspace"></a>

**`watchThreadWorkspace`** · `src/frontend/lib/client/state/threadWorkspace.ts:52-65` · function · ×1 files · ×1 uses

```ts
export function watchThreadWorkspace(threadId: string): () => void
```

Poll the thread's workspace while at least one caller watches it; the returned function ends this caller's watch.
