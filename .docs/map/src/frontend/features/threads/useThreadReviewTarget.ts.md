# `src/frontend/features/threads/useThreadReviewTarget.ts`

Lets a diff review be sent to an agent thread that works in the reviewed folder.

Offers the user's threads working in the diff's folder or below it, newest first and the newest preselected. The review goes to the chosen thread as one message.

Consumes:
- The user's live thread list, with each thread's working folder and status

Provides:
- A review target in the shape the editor's diff viewer expects, or undefined when no thread works in the folder

Invariants:
- This feature may not import the editor feature: the shape is repeated here and the caller hands it over
- A folder contains only itself and paths below it, never a sibling whose name starts the same

Facts:
- Without a target the diff viewer falls back to copying the review to the clipboard
- A running thread gets the review as steering of its current turn, any other as a new prompt
- If the chosen thread leaves the list, the newest one is used instead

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
