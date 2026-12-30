# `src/frontend/hooks/useFileOpening.ts`

Finishes the timing of opening a file once a view shows its content, or cancels it when loading fails.

Consumes:
- The performance library's `open_file` interaction, started elsewhere

Provides:
- For a file view: a painted mark keyed by the file's path when shown, a cancel on failure

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imports

- [`src/frontend/lib/perf/index.ts`](../lib/perf/index.ts.md)

## Imported by

- [`src/frontend/features/editor/MarkdownEditor.tsx`](../features/editor/MarkdownEditor.tsx.md)
- [`src/frontend/features/editor/RootFileView.tsx`](../features/editor/RootFileView.tsx.md)
- [`src/frontend/features/editor/TextDocumentEditor.tsx`](../features/editor/TextDocumentEditor.tsx.md)
- [`src/frontend/features/notebook/NotebookEditor.tsx`](../features/notebook/NotebookEditor.tsx.md)
- [`src/frontend/features/workbench/Workbench.tsx`](../features/workbench/Workbench.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useFileOpening`](#interface-useFileOpening) | function | ×5 | ×6 |  | `src/frontend/hooks/useFileOpening.ts:7-12` |

<a id="interface-useFileOpening"></a>

**`useFileOpening`** · `src/frontend/hooks/useFileOpening.ts:7-12` · function · ×5 files · ×6 uses

```ts
export function useFileOpening(path: string, isShown: boolean, hasFailed: boolean): void
```
