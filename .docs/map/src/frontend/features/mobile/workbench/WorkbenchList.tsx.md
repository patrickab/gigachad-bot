# `src/frontend/features/mobile/workbench/WorkbenchList.tsx`

The phone's list of workbench documents, Markdown and LaTeX, grouped by project.

Consumes:
- The shared project and document lists of the data layer, kept current while the list is shown
- The rule deciding which documents open in the workbench, shared with the desktop

Provides:
- The workbench files inside a promoted LaTeX project folder as entries of their own, by their paths on disk; other files there, such as images, are left out

Facts:
- Loose notes are left out because the backend refuses to prepare them for the workbench
- Archived projects and projects without workbench documents show no group

## Directory

- [`src/frontend/features/mobile/workbench/`](../workbench.md)

## Imports

- [`src/frontend/components/ui/DocumentLoadState.tsx`](../../../components/ui/DocumentLoadState.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/features/mobile/routes.ts`](../routes.ts.md)
- [`src/frontend/hooks/useResource.ts`](../../../hooks/useResource.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/files.ts`](../../../lib/domain/files.ts.md)
- [`src/frontend/lib/domain/projects.ts`](../../../lib/domain/projects.ts.md)
- [`src/frontend/lib/domain/workbench.ts`](../../../lib/domain/workbench.ts.md)

## Imported by

- [`src/frontend/app/m/workbench/page.tsx`](../../../app/m/workbench/page.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`WorkbenchList`](#interface-WorkbenchList) | function | ×1 | ×1 | Every active project's workbench documents, grouped by project. | `src/frontend/features/mobile/workbench/WorkbenchList.tsx:45-56` |
| [`WorkbenchEntry`](#interface-WorkbenchEntry) | interface | ×0 | ×0 | A listed workbench document: the path `/m/document` opens and the name shown. | `src/frontend/features/mobile/workbench/WorkbenchList.tsx:23-26` |
| [`workbenchEntriesOf`](#interface-workbenchEntriesOf) | function | ×0 | ×0 | The workbench documents of a project's document list: its own workbench files, then those inside its folder entries. | `src/frontend/features/mobile/workbench/WorkbenchList.tsx:37-42` |

<a id="interface-WorkbenchList"></a>

**`WorkbenchList`** · `src/frontend/features/mobile/workbench/WorkbenchList.tsx:45-56` · function · ×1 files · ×1 uses

```tsx
export function WorkbenchList()
```

Every active project's workbench documents, grouped by project.

<a id="interface-WorkbenchEntry"></a>

**`WorkbenchEntry`** · `src/frontend/features/mobile/workbench/WorkbenchList.tsx:23-26` · interface · ×0 files · ×0 uses

```tsx
export interface WorkbenchEntry
```

A listed workbench document: the path `/m/document` opens and the name shown.

<a id="interface-workbenchEntriesOf"></a>

**`workbenchEntriesOf`** · `src/frontend/features/mobile/workbench/WorkbenchList.tsx:37-42` · function · ×0 files · ×0 uses

```tsx
export function workbenchEntriesOf(documents: readonly ProjectDocument[]): WorkbenchEntry[]
```

The workbench documents of a project's document list: its own workbench files, then those inside its folder entries.
