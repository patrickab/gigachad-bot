# `src/frontend/hooks/useFileOpening.ts`

Ends the `open_file` measurement of a view that shows the file at `path`: painted once its text shows, cancelled when…

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imports

- [`src/frontend/lib/perf/index.ts`](../lib/perf/index.ts.md)

## Imported by

- [`src/frontend/features/editor/RootFileView.tsx`](../features/editor/RootFileView.tsx.md)
- [`src/frontend/features/editor/TextDocumentEditor.tsx`](../features/editor/TextDocumentEditor.tsx.md)
- [`src/frontend/features/notebook/NotebookEditor.tsx`](../features/notebook/NotebookEditor.tsx.md)
- [`src/frontend/features/workbench/Workbench.tsx`](../features/workbench/Workbench.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useFileOpening`](#interface-useFileOpening) | function | ×4 | ×5 |  | `src/frontend/hooks/useFileOpening.ts:7-12` |

<a id="interface-useFileOpening"></a>

**`useFileOpening`** · `src/frontend/hooks/useFileOpening.ts:7-12` · function · ×4 files · ×5 uses

```ts
export function useFileOpening(path: string, isShown: boolean, hasFailed: boolean): void
```
