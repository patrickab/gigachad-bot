# `src/frontend/lib/domain/workbench.ts`

Decides which files open in the LaTeX and Markdown workbench and updates their paths when a project is renamed

The workbench is the app's editor for LaTeX and Markdown files on disk. A project's files there lie in a folder named after the project, so renaming the project moves them, and paths the frontend still holds have to follow.

Consumes:
- File extensions, and the folder layout `<root>/workbench/<kind>/<slug>/<stem>/`

Provides:
- The workbench kind of a path, and whether it opens there at all
- The new location of a workbench path after a project rename

Invariants:
- The kinds double as folder names on disk: renaming one breaks the path relocation

Facts:
- Notes (`note/<name>`) stay in the document editor even though they are Markdown
- A path changes only when the old slug sits directly below `workbench/<kind>` with something after it, so other folders of the same name stay untouched
- With several matches only the last one in the path is replaced

## Directory

- [`src/frontend/lib/domain/`](../domain.md)

## Imports

- [`src/frontend/lib/paths.ts`](../paths.ts.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../app/_components/AppShell.tsx.md)
- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/editor/RootFileView.tsx`](../../features/editor/RootFileView.tsx.md)
- [`src/frontend/features/mobile/files/FileBrowser.tsx`](../../features/mobile/files/FileBrowser.tsx.md)
- [`src/frontend/features/mobile/workbench/DocumentScreen.tsx`](../../features/mobile/workbench/DocumentScreen.tsx.md)
- [`src/frontend/features/mobile/workbench/WorkbenchList.tsx`](../../features/mobile/workbench/WorkbenchList.tsx.md)
- [`src/frontend/features/navigation/itemKinds.ts`](../../features/navigation/itemKinds.ts.md)
- [`src/frontend/features/navigation/tabs.ts`](../../features/navigation/tabs.ts.md)
- [`src/frontend/features/workbench/InsertIntoDocument.tsx`](../../features/workbench/InsertIntoDocument.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`workbenchKindOf`](#interface-workbenchKindOf) | function | ×7 | ×11 | The workbench kind of the file at `path` by its extension: `.tex .bib .sty .cls` LaTeX, `.md` Markdown, else null. | `src/frontend/lib/domain/workbench.ts:11-16` |
| [`opensInWorkbench`](#interface-opensInWorkbench) | function | ×4 | ×5 | Whether storage key or disk path `path` opens in the workbench: a `.tex .bib .sty .cls` or `.md` file, except notes… | `src/frontend/lib/domain/workbench.ts:19-21` |
| [`relocatedProjectPath`](#interface-relocatedProjectPath) | function | ×1 | ×1 | `path`, a file or a workbench folder of project `oldSlug`, as it is named once the project is `newSlug`; any other path… | `src/frontend/lib/domain/workbench.ts:43-48` |
| [`relocatedWorkbenchPath`](#interface-relocatedWorkbenchPath) | function | ×1 | ×1 | Disk path `path` after project `oldSlug` became `newSlug`, else `path` itself. | `src/frontend/lib/domain/workbench.ts:29-40` |
| [`WorkbenchKind`](#interface-WorkbenchKind) | type | ×0 | ×0 | The file types the workbench opens. | `src/frontend/lib/domain/workbench.ts:4` |

<a id="interface-workbenchKindOf"></a>

**`workbenchKindOf`** · `src/frontend/lib/domain/workbench.ts:11-16` · function · ×7 files · ×11 uses

```ts
export function workbenchKindOf(path: string): WorkbenchKind | null
```

The workbench kind of the file at `path` by its extension: `.tex .bib .sty .cls` LaTeX, `.md` Markdown, else null.

<a id="interface-opensInWorkbench"></a>

**`opensInWorkbench`** · `src/frontend/lib/domain/workbench.ts:19-21` · function · ×4 files · ×5 uses

```ts
export function opensInWorkbench(path: string): boolean
```

Whether storage key or disk path `path` opens in the workbench: a `.tex .bib .sty .cls` or `.md` file, except notes (`note/<name>`), which stay in the document editor.

<a id="interface-relocatedProjectPath"></a>

**`relocatedProjectPath`** · `src/frontend/lib/domain/workbench.ts:43-48` · function · ×1 files · ×1 uses

```ts
export function relocatedProjectPath(path: string, oldSlug: string, newSlug: string): string
```

`path`, a file or a workbench folder of project `oldSlug`, as it is named once the project is `newSlug`; any other path stays.

<a id="interface-relocatedWorkbenchPath"></a>

**`relocatedWorkbenchPath`** · `src/frontend/lib/domain/workbench.ts:29-40` · function · ×1 files · ×1 uses

```ts
export function relocatedWorkbenchPath(path: string, oldSlug: string, newSlug: string): string
```

Disk path `path` after project `oldSlug` became `newSlug`, else `path` itself.

- A project's workbench files live under `<root>/workbench/<kind>/<slug>/<stem>/`, a project rename moves that folder
- Only a path at or below a `<stem>` folder of that shape (or a `<slug>` folder plus one segment, indistinguishable from a folder entry) changes, so a root or file merely named like the folders stays

<a id="interface-WorkbenchKind"></a>

**`WorkbenchKind`** · `src/frontend/lib/domain/workbench.ts:4` · type · ×0 files · ×0 uses

```ts
export type WorkbenchKind
```

The file types the workbench opens.
