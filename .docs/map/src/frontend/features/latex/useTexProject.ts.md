# `src/frontend/features/latex/useTexProject.ts`

Reads which LaTeX project a file belongs to: its folder, its root document, or the files that could be the root.

Consumes:
- The backend's project detection, and its write of a chosen root into the file

Provides:
- Keeps the previous project until a new answer arrives, so switching files never blanks the workbench
- A failed root choice rejects to the caller; a failed read is kept as an error text

Invariants:
- Reads and root choices share one latest-request guard, so a read in flight cannot undo a choice the user just made

Facts:
- Choosing a root changes the LaTeX file on disk, not only the view

## Directory

- [`src/frontend/features/latex/`](../latex.md)

## Imports

- [`src/frontend/hooks/useLatestRequest.ts`](../../hooks/useLatestRequest.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/latex.ts`](../../lib/domain/latex.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/latex/LatexWorkbench.tsx`](LatexWorkbench.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useTexProject`](#interface-useTexProject) | function | ×1 | ×1 | The LaTeX project of the file at `path`: its folder, its root and, without a root, the files that could be one. | `src/frontend/features/latex/useTexProject.ts:17-42` |

<a id="interface-useTexProject"></a>

**`useTexProject`** · `src/frontend/features/latex/useTexProject.ts:17-42` · function · ×1 files · ×1 uses

```ts
export function useTexProject(path: string)
```

The LaTeX project of the file at `path`: its folder, its root and, without a root, the files that could be one.

- Another `path` or `reload()` asks the backend again, the project it had stays until the answer comes, so a buffer switch never blanks the workbench
- `error` says why the latest read failed, the owner shows it only while there is no project yet
- `choose(root)` writes the root into the file at `path` and takes the project the backend answers, a failure throws
