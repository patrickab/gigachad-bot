# `src/frontend/features/threads/useThreadReviewTarget.ts`

A diff review's delivery to an agent thread: the candidates are the user's threads working in the diff's folder or…

## Directory

- [`src/frontend/features/threads/`](../threads.md)

## Imports

- [`src/frontend/features/threads/threadLists.ts`](threadLists.ts.md)
- [`src/frontend/features/threads/types.ts`](types.ts.md)
- [`src/frontend/lib/backend/api/index.ts`](../../lib/backend/api/index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ReviewTargetOption`](#interface-ReviewTargetOption) | interface | ×0 | ×0 |  | `src/frontend/features/threads/useThreadReviewTarget.ts:12-15` |
| [`ThreadReviewTarget`](#interface-ThreadReviewTarget) | interface | ×0 | ×0 | A review target with a choice among threads; `send` posts the text to the chosen one. | `src/frontend/features/threads/useThreadReviewTarget.ts:18-22` |
| [`isWithinFolder`](#interface-isWithinFolder) | function | ×0 | ×0 | `cwd` is `folder` itself or a path inside it, never a sibling sharing its name as a prefix. | `src/frontend/features/threads/useThreadReviewTarget.ts:29-33` |
| [`useThreadReviewTarget`](#interface-useThreadReviewTarget) | function | ×0 | ×0 | The review target for the diff of `folder`, undefined while no thread of the user works there. | `src/frontend/features/threads/useThreadReviewTarget.ts:51-70` |

<a id="interface-ReviewTargetOption"></a>

**`ReviewTargetOption`** · `src/frontend/features/threads/useThreadReviewTarget.ts:12-15` · interface · ×0 files · ×0 uses

```ts
export interface ReviewTargetOption
```

<a id="interface-ThreadReviewTarget"></a>

**`ThreadReviewTarget`** · `src/frontend/features/threads/useThreadReviewTarget.ts:18-22` · interface · ×0 files · ×0 uses

```ts
export interface ThreadReviewTarget
```

A review target with a choice among threads; `send` posts the text to the chosen one.

<a id="interface-isWithinFolder"></a>

**`isWithinFolder`** · `src/frontend/features/threads/useThreadReviewTarget.ts:29-33` · function · ×0 files · ×0 uses

```ts
export function isWithinFolder(cwd: string, folder: string): boolean
```

`cwd` is `folder` itself or a path inside it, never a sibling sharing its name as a prefix.

<a id="interface-useThreadReviewTarget"></a>

**`useThreadReviewTarget`** · `src/frontend/features/threads/useThreadReviewTarget.ts:51-70` · function · ×0 files · ×0 uses

```ts
export function useThreadReviewTarget(folder: string): ThreadReviewTarget | undefined
```

The review target for the diff of `folder`, undefined while no thread of the user works there.
