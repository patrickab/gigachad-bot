# `src/frontend/lib/domain/projects.ts`

Types of projects, their files and kanban cards, and the lookup of a file's display name within a project

Consumes:
- The generated API schema, where a card's state is a plain string and a document's children are untyped

Provides:
- Project data with the card state limited to the three kanban columns and folder contents typed as a file tree
- A project file type that can name the PDF it was extracted from (`extraction_of`, set only by a project's document list)
- A listed project with `folder`, its folder on disk, beside `linked_root`, what the user linked
- The display name a project gives a file

Facts:
- The narrowed fields are asserted, not checked at runtime
- A document can be a folder: a promoted LaTeX project has the mime `inode/directory` and carries its tree in `children`
- No display name means the file is shown under its own name; the caller supplies that fallback

## Directory

- [`src/frontend/lib/domain/`](../domain.md)

## Imports

- [`src/frontend/lib/domain/files.ts`](files.ts.md)

## Imported by

- [`src/frontend/contexts/ProjectContext.tsx`](../../contexts/ProjectContext.tsx.md)
- [`src/frontend/features/chat/ChatPicker.tsx`](../../features/chat/ChatPicker.tsx.md)
- [`src/frontend/features/chat/useProjectDocuments.ts`](../../features/chat/useProjectDocuments.ts.md)
- [`src/frontend/features/editor/DocumentPicker.tsx`](../../features/editor/DocumentPicker.tsx.md)
- [`src/frontend/features/editor/InsertVisual.tsx`](../../features/editor/InsertVisual.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/CanvasAddMenu.tsx`](../../features/editor/canvas/attachments/CanvasAddMenu.tsx.md)
- [`src/frontend/features/mobile/canvas/CanvasList.tsx`](../../features/mobile/canvas/CanvasList.tsx.md)
- [`src/frontend/features/mobile/files/FileBrowser.tsx`](../../features/mobile/files/FileBrowser.tsx.md)
- [`src/frontend/features/mobile/sessions/sessionEntries.ts`](../../features/mobile/sessions/sessionEntries.ts.md)
- [`src/frontend/features/mobile/workbench/WorkbenchList.tsx`](../../features/mobile/workbench/WorkbenchList.tsx.md)
- [`src/frontend/features/navigation/useCodeMounts.ts`](../../features/navigation/useCodeMounts.ts.md)
- [`src/frontend/features/navigation/useProjectActions.ts`](../../features/navigation/useProjectActions.ts.md)
- [`src/frontend/features/navigation/useWorkspaceDocuments.ts`](../../features/navigation/useWorkspaceDocuments.ts.md)
- [`src/frontend/features/navigation/workspaceTree.ts`](../../features/navigation/workspaceTree.ts.md)
- [`src/frontend/features/projects/ProjectDashboard.tsx`](../../features/projects/ProjectDashboard.tsx.md)
- [`src/frontend/lib/client/api/documents.ts`](../client/api/documents.ts.md)
- [`src/frontend/lib/client/api/projects.ts`](../client/api/projects.ts.md)
- [`src/frontend/lib/client/state/resources.ts`](../client/state/resources.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ProjectListItem`](#interface-ProjectListItem) | type | ×11 | ×19 | `file_names` holds the display names the project gives its files, by path. `folder` is its folder on disk:… | `src/frontend/lib/domain/projects.ts:27` |
| [`ProjectDocument`](#interface-ProjectDocument) | type | ×10 | ×31 | A project file; `name` is its display name, else its file name. A folder entry (`mime` "inode/directory", a promoted… | `src/frontend/lib/domain/projects.ts:12-15` |
| [`ProjectData`](#interface-ProjectData) | type | ×2 | ×8 |  | `src/frontend/lib/domain/projects.ts:21` |
| [`KanbanCard`](#interface-KanbanCard) | type | ×1 | ×4 |  | `src/frontend/lib/domain/projects.ts:19` |
| [`KanbanColumnId`](#interface-KanbanColumnId) | type | ×1 | ×12 |  | `src/frontend/lib/domain/projects.ts:17` |
| [`displayName`](#interface-displayName) | function | ×1 | ×1 | The display name project `slug` gives its file `path`, undefined when it has none. | `src/frontend/lib/domain/projects.ts:32-34` |

<a id="interface-ProjectListItem"></a>

**`ProjectListItem`** · `src/frontend/lib/domain/projects.ts:27` · type · ×11 files · ×19 uses

```ts
export type ProjectListItem
```

`file_names` holds the display names the project gives its files, by path. `folder` is its folder on disk:
`linked_root`, what the user linked, else the mount named like its slug.

<a id="interface-ProjectDocument"></a>

**`ProjectDocument`** · `src/frontend/lib/domain/projects.ts:12-15` · type · ×10 files · ×31 uses

```ts
export type ProjectDocument
```

A project file; `name` is its display name, else its file name.
A folder entry (`mime` "inode/directory", a promoted LaTeX project) carries its file tree in `children`, null for a file.
A PDF's extraction, listed in a project, names the PDF's path in `extraction_of`.

<a id="interface-ProjectData"></a>

**`ProjectData`** · `src/frontend/lib/domain/projects.ts:21` · type · ×2 files · ×8 uses

```ts
export type ProjectData
```

<a id="interface-KanbanCard"></a>

**`KanbanCard`** · `src/frontend/lib/domain/projects.ts:19` · type · ×1 files · ×4 uses

```ts
export type KanbanCard
```

<a id="interface-KanbanColumnId"></a>

**`KanbanColumnId`** · `src/frontend/lib/domain/projects.ts:17` · type · ×1 files · ×12 uses

```ts
export type KanbanColumnId
```

<a id="interface-displayName"></a>

**`displayName`** · `src/frontend/lib/domain/projects.ts:32-34` · function · ×1 files · ×1 uses

```ts
export function displayName(projects: ProjectDisplayNames[], slug: string | null | undefined, path: string): string | undefined
```

The display name project `slug` gives its file `path`, undefined when it has none.
