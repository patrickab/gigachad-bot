# `src/frontend/features/editor/diff/useDrawnRows.ts`

How much of a diff is drawn: first what a pane shows, then by itself the rest, or all at once on request.

## Directory

- [`src/frontend/features/editor/diff/`](../diff.md)

## Imports

- [`src/frontend/components/ui/center.ts`](../../../components/ui/center.ts.md)
- [`src/frontend/features/editor/diff/useRootDiff.ts`](useRootDiff.ts.md)
- [`src/frontend/lib/domain/files.ts`](../../../lib/domain/files.ts.md)

## Imported by

- [`src/frontend/features/editor/diff/DiffSurface.tsx`](DiffSurface.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useDrawnRows`](#interface-useDrawnRows) | function | ×1 | ×1 | How many rows of a file are drawn: Infinity for all, 0 for a file that is not there yet. | `src/frontend/features/editor/diff/useDrawnRows.ts:58-75` |

<a id="interface-useDrawnRows"></a>

**`useDrawnRows`** · `src/frontend/features/editor/diff/useDrawnRows.ts:58-75` · function · ×1 files · ×1 uses

```ts
export function useDrawnRows(container: RefObject<HTMLElement | null>, files: RootDiffFiles["files"] | undefined, patches: Record<string, FilePatch>)
```

How many rows of a file are drawn: Infinity for all, 0 for a file that is not there yet.

- Files and rows are only appended, without a stand-in for those to come: a guessed height would move what is on screen
- The rest waits for the patches of the first files, then until `container` keeps its width: while a sidebar opens beside it, each width would lay out all lines anew
- Once all is drawn, later changes of the files are drawn at once; without `files` it starts over
