# `src/frontend/features/workbench/useWorkbenchNotice.ts`

Holds the single error notice a workbench shows when something beside the editor fails.

Provides:
- The latest reported notice wins, whichever part reported it
- A success clears the notice only when it comes from the part that reported it

## Directory

- [`src/frontend/features/workbench/`](../workbench.md)

## Imported by

- [`src/frontend/features/latex/LatexComments.tsx`](../latex/LatexComments.tsx.md)
- [`src/frontend/features/latex/LatexWorkbench.tsx`](../latex/LatexWorkbench.tsx.md)
- [`src/frontend/features/latex/useLatexTemplates.ts`](../latex/useLatexTemplates.ts.md)
- [`src/frontend/features/latex/useSynctex.ts`](../latex/useSynctex.ts.md)
- [`src/frontend/features/workbench/InsertIntoDocument.tsx`](InsertIntoDocument.tsx.md)
- [`src/frontend/features/workbench/MarkdownWorkbench.tsx`](MarkdownWorkbench.tsx.md)
- [`src/frontend/features/workbench/NotebookWorkbench.tsx`](NotebookWorkbench.tsx.md)
- [`src/frontend/features/workbench/Workbench.tsx`](Workbench.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ReportNotice`](#interface-ReportNotice) | type | ×5 | ×7 | Report what went wrong in `source`, null once its next attempt worked. | `src/frontend/features/workbench/useWorkbenchNotice.ts:7` |
| [`useWorkbenchNotice`](#interface-useWorkbenchNotice) | function | ×3 | ×3 | The latest notice wins. Reporting null clears it only when it came from the same source. | `src/frontend/features/workbench/useWorkbenchNotice.ts:15-21` |
| [`WorkbenchNoticeChannel`](#interface-WorkbenchNoticeChannel) | interface | ×1 | ×1 |  | `src/frontend/features/workbench/useWorkbenchNotice.ts:9-12` |

<a id="interface-ReportNotice"></a>

**`ReportNotice`** · `src/frontend/features/workbench/useWorkbenchNotice.ts:7` · type · ×5 files · ×7 uses

```ts
export type ReportNotice
```

Report what went wrong in `source`, null once its next attempt worked.

<a id="interface-useWorkbenchNotice"></a>

**`useWorkbenchNotice`** · `src/frontend/features/workbench/useWorkbenchNotice.ts:15-21` · function · ×3 files · ×3 uses

```ts
export function useWorkbenchNotice(): WorkbenchNoticeChannel
```

The latest notice wins. Reporting null clears it only when it came from the same source.

<a id="interface-WorkbenchNoticeChannel"></a>

**`WorkbenchNoticeChannel`** · `src/frontend/features/workbench/useWorkbenchNotice.ts:9-12` · interface · ×1 files · ×1 uses

```ts
export interface WorkbenchNoticeChannel
```
