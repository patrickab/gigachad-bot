# `src/frontend/features/threads/threadLists.ts`

Gives components the catalogue of agent engines and their models.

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

- [`src/frontend/features/mobile/new/NewSession.tsx`](../mobile/new/NewSession.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadModelPicker.tsx`](../mobile/thread/ThreadModelPicker.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](../pi/PiTab.tsx.md)
- [`src/frontend/features/pi/ThreadView.tsx`](../pi/ThreadView.tsx.md)
- [`src/frontend/features/schedules/TaskForm.tsx`](../schedules/TaskForm.tsx.md)
- [`src/frontend/features/threads/useThread.ts`](useThread.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useHarnessCatalog`](#interface-useHarnessCatalog) | function | ×4 | ×5 | Every harness with the state of the read; `isSettled` once it answered or failed. | `src/frontend/features/threads/threadLists.ts:13-16` |
| [`useHarnesses`](#interface-useHarnesses) | function | ×2 | ×2 | Every harness, empty until read. | `src/frontend/features/threads/threadLists.ts:8-10` |

<a id="interface-useHarnessCatalog"></a>

**`useHarnessCatalog`** · `src/frontend/features/threads/threadLists.ts:13-16` · function · ×4 files · ×5 uses

```ts
export function useHarnessCatalog(): { harnesses: Harness[]; error: string | null; isSettled: boolean }
```

Every harness with the state of the read; `isSettled` once it answered or failed.

<a id="interface-useHarnesses"></a>

**`useHarnesses`** · `src/frontend/features/threads/threadLists.ts:8-10` · function · ×2 files · ×2 uses

```ts
export function useHarnesses(): Harness[]
```

Every harness, empty until read.
