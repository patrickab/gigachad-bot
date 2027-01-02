# `src/frontend/lib/domain/workbench.ts`

Decides which files open in the LaTeX and Markdown workbench and which paths a project rename moves, and to where.

The workbench is the app's editor for LaTeX and Markdown files on disk. Renaming a project moves its files, stored ones and those in the workbench folder named after it, so paths the frontend still holds have to follow.

Consumes:
- File extensions, and the folder layout `<root>/workbench/<kind>/<slug>/<stem>/` of disk files, `project/<slug>/` of stored keys and `graph/<slug>/` of architecture files

Provides:
- The workbench kind of a path, and whether it opens there at all
- The new name of a stored key, workbench file or workbench folder after a project rename
- Whether a rename of a project moves the file at a path

Invariants:
- The kinds double as folder names on disk: renaming one breaks the path relocation

Facts:
- Notes (`note/<name>`) stay in the document editor even though they are Markdown
- A disk path changes only when the old slug sits directly below `workbench/<kind>`, so other folders of the same name stay untouched; with several matches only the last one in the path is replaced
- An architecture path (`graph/<slug>/...`) counts as moved by a rename but is not relocated here

## Directory

- [`src/frontend/lib/domain/`](../domain.md)

## Imports

- [`src/frontend/lib/paths.ts`](../paths.ts.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../app/_components/AppShell.tsx.md)
- [`src/frontend/app/_components/AppSidebar.tsx`](../../app/_components/AppSidebar.tsx.md)
- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/editor/RootFileView.tsx`](../../features/editor/RootFileView.tsx.md)
- [`src/frontend/features/editor/openDocuments.ts`](../../features/editor/openDocuments.ts.md)
- [`src/frontend/features/mobile/files/FileBrowser.tsx`](../../features/mobile/files/FileBrowser.tsx.md)
- [`src/frontend/features/mobile/workbench/DocumentScreen.tsx`](../../features/mobile/workbench/DocumentScreen.tsx.md)
- [`src/frontend/features/mobile/workbench/WorkbenchList.tsx`](../../features/mobile/workbench/WorkbenchList.tsx.md)
- [`src/frontend/features/navigation/SidebarBody.tsx`](../../features/navigation/SidebarBody.tsx.md)
- [`src/frontend/features/navigation/itemKinds.ts`](../../features/navigation/itemKinds.ts.md)
- [`src/frontend/features/navigation/tabs.ts`](../../features/navigation/tabs.ts.md)
- [`src/frontend/features/navigation/useWorkspaceDocuments.ts`](../../features/navigation/useWorkspaceDocuments.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`workbenchKindOf`](#interface-workbenchKindOf) | function | ×6 | ×10 |  | `src/frontend/lib/domain/workbench.ts:10-15` |
| [`opensInWorkbench`](#interface-opensInWorkbench) | function | ×4 | ×7 | Takes a storage key or disk path and the kinds that can open. Notes (`note/&lt;name>`) stay in the document editor. | `src/frontend/lib/domain/workbench.ts:18-21` |
| [`WorkbenchKind`](#interface-WorkbenchKind) | type | ×3 | ×3 |  | `src/frontend/lib/domain/workbench.ts:4` |
| [`WORKBENCH_KINDS`](#interface-WORKBENCH_KINDS) | constant | ×2 | ×2 |  | `src/frontend/lib/domain/workbench.ts:6` |
| [`isPathOfProject`](#interface-isPathOfProject) | function | ×1 | ×1 | Whether renaming the project `slug` moves the file at `path`: a stored, architecture or workbench file of it. | `src/frontend/lib/domain/workbench.ts:49-51` |
| [`relocatedProjectPath`](#interface-relocatedProjectPath) | function | ×1 | ×1 | `path`, a file or a workbench folder of project `oldSlug`, as it is named once the project is `newSlug`; any other path… | `src/frontend/lib/domain/workbench.ts:41-46` |
| [`relocatedWorkbenchPath`](#interface-relocatedWorkbenchPath) | function | ×1 | ×1 | Disk path `path` after project `oldSlug` became `newSlug`, else `path` itself. Only a path below… | `src/frontend/lib/domain/workbench.ts:27-38` |

<a id="interface-workbenchKindOf"></a>

**`workbenchKindOf`** · `src/frontend/lib/domain/workbench.ts:10-15` · function · ×6 files · ×10 uses

```ts
export function workbenchKindOf(path: string): WorkbenchKind | null
```

<a id="interface-opensInWorkbench"></a>

**`opensInWorkbench`** · `src/frontend/lib/domain/workbench.ts:18-21` · function · ×4 files · ×7 uses

```ts
export function opensInWorkbench(path: string, available: readonly WorkbenchKind[] = WORKBENCH_KINDS): boolean
```

Takes a storage key or disk path and the kinds that can open. Notes (`note/<name>`) stay in the document editor.

<a id="interface-WorkbenchKind"></a>

**`WorkbenchKind`** · `src/frontend/lib/domain/workbench.ts:4` · type · ×3 files · ×3 uses

```ts
export type WorkbenchKind
```

<a id="interface-WORKBENCH_KINDS"></a>

**`WORKBENCH_KINDS`** · `src/frontend/lib/domain/workbench.ts:6` · constant · ×2 files · ×2 uses

```ts
export const WORKBENCH_KINDS: readonly WorkbenchKind[]
```

<a id="interface-isPathOfProject"></a>

**`isPathOfProject`** · `src/frontend/lib/domain/workbench.ts:49-51` · function · ×1 files · ×1 uses

```ts
export function isPathOfProject(path: string, slug: string): boolean
```

Whether renaming the project `slug` moves the file at `path`: a stored, architecture or workbench file of it.

<a id="interface-relocatedProjectPath"></a>

**`relocatedProjectPath`** · `src/frontend/lib/domain/workbench.ts:41-46` · function · ×1 files · ×1 uses

```ts
export function relocatedProjectPath(path: string, oldSlug: string, newSlug: string): string
```

`path`, a file or a workbench folder of project `oldSlug`, as it is named once the project is `newSlug`; any other path stays.

<a id="interface-relocatedWorkbenchPath"></a>

**`relocatedWorkbenchPath`** · `src/frontend/lib/domain/workbench.ts:27-38` · function · ×1 files · ×1 uses

```ts
export function relocatedWorkbenchPath(path: string, oldSlug: string, newSlug: string): string
```

Disk path `path` after project `oldSlug` became `newSlug`, else `path` itself. Only a path below
`workbench/<kind>/<slug>/` changes, so a root or file merely named like these folders stays.
