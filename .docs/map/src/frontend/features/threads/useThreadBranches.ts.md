# `src/frontend/features/threads/useThreadBranches.ts`

The branches a new session in a folder can start from, for the desktop's and the phone's start screen.

## Directory

- [`src/frontend/features/threads/`](../threads.md)

## Imports

- [`src/frontend/hooks/useLoaded.ts`](../../hooks/useLoaded.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)

## Imported by

- [`src/frontend/features/mobile/new/NewSession.tsx`](../mobile/new/NewSession.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](../pi/PiTab.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`startBranchOf`](#interface-startBranchOf) | function | ×2 | ×4 | The branch to start from: the picked one while it is still offered, else the current one. | `src/frontend/features/threads/useThreadBranches.ts:15-18` |
| [`useThreadBranches`](#interface-useThreadBranches) | function | ×2 | ×2 | Branches change behind an open screen: after a refused start, `readAgain`. | `src/frontend/features/threads/useThreadBranches.ts:9-12` |

<a id="interface-startBranchOf"></a>

**`startBranchOf`** · `src/frontend/features/threads/useThreadBranches.ts:15-18` · function · ×2 files · ×4 uses

```ts
export function startBranchOf(branches: ThreadBranches | null | undefined, picked: string | null): string | null
```

The branch to start from: the picked one while it is still offered, else the current one.

<a id="interface-useThreadBranches"></a>

**`useThreadBranches`** · `src/frontend/features/threads/useThreadBranches.ts:9-12` · function · ×2 files · ×2 uses

```ts
export function useThreadBranches(cwd: string | null): { branches: ThreadBranches | null | undefined; readAgain: () => void }
```

Branches change behind an open screen: after a refused start, `readAgain`.
