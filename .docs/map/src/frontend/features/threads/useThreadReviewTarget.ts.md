# `src/frontend/features/threads/useThreadReviewTarget.ts`

Offers the user's threads working in a diff's folder as targets to send a review to, newest created first.

Candidates are filtered by path prefix of `thread.cwd` against the diff's folder; no worktree or repository resolution, so a thread in a linked worktree outside the folder is not offered.

Consumes:
- useThreads() (all the user's threads)
- sendToThread (`POST /api/threads/{id}/send`, steer while running, else prompt)

Provides:
- useThreadReviewTarget(folder), isWithinFolder(cwd, folder)

Invariants:
- No candidate yields undefined and the diff viewer keeps its clipboard copy

Facts:
- A turn entry point: the review goes straight to a thread via send

## Directory

- [`src/frontend/features/threads/`](../threads.md)

## Imports

- [`src/frontend/features/threads/threadLists.ts`](threadLists.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ReviewTargetOption`](#interface-ReviewTargetOption) | interface | ×0 | ×0 |  | `src/frontend/features/threads/useThreadReviewTarget.ts:11-14` |
| [`ThreadReviewTarget`](#interface-ThreadReviewTarget) | interface | ×0 | ×0 | A review target with a choice among threads; `send` posts the text to the chosen one. | `src/frontend/features/threads/useThreadReviewTarget.ts:17-21` |
| [`isWithinFolder`](#interface-isWithinFolder) | function | ×0 | ×0 | `cwd` is `folder` itself or a path inside it, never a sibling sharing its name as a prefix. | `src/frontend/features/threads/useThreadReviewTarget.ts:28-32` |
| [`useThreadReviewTarget`](#interface-useThreadReviewTarget) | function | ×0 | ×0 | The review target for the diff of `folder`, undefined while no thread of the user works there. | `src/frontend/features/threads/useThreadReviewTarget.ts:50-69` |

<a id="interface-ReviewTargetOption"></a>

**`ReviewTargetOption`** · `src/frontend/features/threads/useThreadReviewTarget.ts:11-14` · interface · ×0 files · ×0 uses

```ts
export interface ReviewTargetOption
```

<a id="interface-ThreadReviewTarget"></a>

**`ThreadReviewTarget`** · `src/frontend/features/threads/useThreadReviewTarget.ts:17-21` · interface · ×0 files · ×0 uses

```ts
export interface ThreadReviewTarget
```

A review target with a choice among threads; `send` posts the text to the chosen one.

<a id="interface-isWithinFolder"></a>

**`isWithinFolder`** · `src/frontend/features/threads/useThreadReviewTarget.ts:28-32` · function · ×0 files · ×0 uses

```ts
export function isWithinFolder(cwd: string, folder: string): boolean
```

`cwd` is `folder` itself or a path inside it, never a sibling sharing its name as a prefix.

<a id="interface-useThreadReviewTarget"></a>

**`useThreadReviewTarget`** · `src/frontend/features/threads/useThreadReviewTarget.ts:50-69` · function · ×0 files · ×0 uses

```ts
export function useThreadReviewTarget(folder: string): ThreadReviewTarget | undefined
```

The review target for the diff of `folder`, undefined while no thread of the user works there.
