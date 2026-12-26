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
- [`src/frontend/features/latex/useSynctex.ts`](../latex/useSynctex.ts.md)
- [`src/frontend/features/workbench/InsertIntoDocument.tsx`](InsertIntoDocument.tsx.md)
- [`src/frontend/features/workbench/MarkdownWorkbench.tsx`](MarkdownWorkbench.tsx.md)
- [`src/frontend/features/workbench/Workbench.tsx`](Workbench.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ReportNotice`](#interface-ReportNotice) | type | ×4 | ×6 | Report what went wrong in `source`, null once its next attempt worked. | `src/frontend/features/workbench/useWorkbenchNotice.ts:6` |
| [`useWorkbenchNotice`](#interface-useWorkbenchNotice) | function | ×2 | ×2 | The notice channel of one workbench, shown in its top bar's status. | `src/frontend/features/workbench/useWorkbenchNotice.ts:21-27` |
| [`WorkbenchNoticeChannel`](#interface-WorkbenchNoticeChannel) | interface | ×1 | ×1 | A workbench's one notice: why the latest thing beside the editor did not work. | `src/frontend/features/workbench/useWorkbenchNotice.ts:9-13` |

<a id="interface-ReportNotice"></a>

**`ReportNotice`** · `src/frontend/features/workbench/useWorkbenchNotice.ts:6` · type · ×4 files · ×6 uses

```ts
export type ReportNotice
```

Report what went wrong in `source`, null once its next attempt worked.

<a id="interface-useWorkbenchNotice"></a>

**`useWorkbenchNotice`** · `src/frontend/features/workbench/useWorkbenchNotice.ts:21-27` · function · ×2 files · ×2 uses

```ts
export function useWorkbenchNotice(): WorkbenchNoticeChannel
```

The notice channel of one workbench, shown in its top bar's status.

- The latest reported notice wins, whatever its source
- A success of the source the shown notice came from clears it, a success of another source leaves it

<a id="interface-WorkbenchNoticeChannel"></a>

**`WorkbenchNoticeChannel`** · `src/frontend/features/workbench/useWorkbenchNotice.ts:9-13` · interface · ×1 files · ×1 uses

```ts
export interface WorkbenchNoticeChannel
```

A workbench's one notice: why the latest thing beside the editor did not work.
