# `src/frontend/features/threads/threadLists.ts`

Gives components the catalogue of available agent engines and their models.

Consumes:
- The shared client-side harness catalogue

Provides:
- The harness catalogue with each harness's models and capabilities, which decide the optional controls a view offers

Facts:
- The simpler harness reader returns an empty list both while loading and after a failure; use the catalogue variant where that difference matters
- Despite the file's name it holds no thread list: components get the session lists from `threadSessions.ts`

## Directory

- [`src/frontend/features/threads/`](../threads.md)

## Imports

- [`src/frontend/hooks/useResource.ts`](../../hooks/useResource.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)

## Imported by

- [`src/frontend/features/mobile/thread/ThreadModelPicker.tsx`](../mobile/thread/ThreadModelPicker.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](../pi/PiTab.tsx.md)
- [`src/frontend/features/pi/ThreadView.tsx`](../pi/ThreadView.tsx.md)
- [`src/frontend/features/threads/useThread.ts`](useThread.ts.md)
- [`src/frontend/features/threads/useThreadReviewTarget.ts`](useThreadReviewTarget.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useHarnessCatalog`](#interface-useHarnessCatalog) | function | ×2 | ×3 | The harness catalog with its read's state: `isSettled` once it answered a value or failed (`error`). | `src/frontend/features/threads/threadLists.ts:22-25` |
| [`useHarnesses`](#interface-useHarnesses) | function | ×2 | ×2 | Every harness and its models, empty until read: feeds the model picker, `capabilities` gate optional controls. | `src/frontend/features/threads/threadLists.ts:17-19` |
| [`useThreads`](#interface-useThreads) | function | ×1 | ×1 | The user's threads matching `filter`, kept live. | `src/frontend/features/threads/threadLists.ts:10-14` |

<a id="interface-useHarnessCatalog"></a>

**`useHarnessCatalog`** · `src/frontend/features/threads/threadLists.ts:22-25` · function · ×2 files · ×3 uses

```ts
export function useHarnessCatalog(): { harnesses: Harness[]; error: string | null; isSettled: boolean }
```

The harness catalog with its read's state: `isSettled` once it answered a value or failed (`error`).

<a id="interface-useHarnesses"></a>

**`useHarnesses`** · `src/frontend/features/threads/threadLists.ts:17-19` · function · ×2 files · ×2 uses

```ts
export function useHarnesses(): Harness[]
```

Every harness and its models, empty until read: feeds the model picker, `capabilities` gate optional controls.

<a id="interface-useThreads"></a>

**`useThreads`** · `src/frontend/features/threads/threadLists.ts:10-14` · function · ×1 files · ×1 uses

```ts
export function useThreads(filter: ThreadListFilter = {}): { threads: ThreadSummary[]; loading: boolean; error: string | null }
```

The user's threads matching `filter`, kept live.
