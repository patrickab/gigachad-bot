# `src/frontend/features/workbench/WorkbenchNotes.tsx`

The short texts of a workbench: a note in place of content, and what went wrong.

## Directory

- [`src/frontend/features/workbench/`](../workbench.md)

## Imports

- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/workbench/DocumentChat.tsx`](DocumentChat.tsx.md)
- [`src/frontend/features/workbench/FileChat.tsx`](FileChat.tsx.md)
- [`src/frontend/features/workbench/NotebookWorkbench.tsx`](NotebookWorkbench.tsx.md)
- [`src/frontend/features/workbench/Workbench.tsx`](Workbench.tsx.md)
- [`src/frontend/features/workbench/WorkbenchChat.tsx`](WorkbenchChat.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`EditorNote`](#interface-EditorNote) | function | ×5 | ×12 | A quiet centered note filling a page or chat. A parent that is no flex column needs `h-full`. | `src/frontend/features/workbench/WorkbenchNotes.tsx:6-8` |
| [`WorkbenchNotice`](#interface-WorkbenchNotice) | function | ×2 | ×4 |  | `src/frontend/features/workbench/WorkbenchNotes.tsx:10-12` |

<a id="interface-EditorNote"></a>

**`EditorNote`** · `src/frontend/features/workbench/WorkbenchNotes.tsx:6-8` · function · ×5 files · ×12 uses

```tsx
export function EditorNote({ children, className, role }: { children: ReactNode; className?: string; role?: "status" })
```

A quiet centered note filling a page or chat. A parent that is no flex column needs `h-full`.

<a id="interface-WorkbenchNotice"></a>

**`WorkbenchNotice`** · `src/frontend/features/workbench/WorkbenchNotes.tsx:10-12` · function · ×2 files · ×4 uses

```tsx
export function WorkbenchNotice({ children }: { children: ReactNode })
```
