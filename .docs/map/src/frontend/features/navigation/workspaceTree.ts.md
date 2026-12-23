# `src/frontend/features/navigation/workspaceTree.ts`

Builds the sidebar's project/code tree rows: per project Chats, Canvases and Files, plus mounts.

Shows how the desktop splits a project's documents list: a canvas is a document whose path ends .canvas; files are the rest minus architecture sources; a doc with children is a promoted LaTeX project folder.

Consumes:
- projectDocumentsResource/notesResource data via useWorkspaceDocuments
- BranchMeta chat histories by slug prefix

Provides:
- projectItems
- workspaceItems
- owningProject

Invariants:
- Canvas = ProjectDocument.path endsWith .canvas
- PDF with an extracted <stem>.md hides the md row

## Directory

- [`src/frontend/features/navigation/`](../navigation.md)

## Imports

- [`src/frontend/components/ui/ArchitectureIcon.tsx`](../../components/ui/ArchitectureIcon.tsx.md)
- [`src/frontend/components/ui/file-tree/FileTree.tsx`](../../components/ui/file-tree/FileTree.tsx.md)
- [`src/frontend/components/ui/file-tree/useInlineRename.ts`](../../components/ui/file-tree/useInlineRename.ts.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/navigation/ArchiveSelector.tsx`](ArchiveSelector.tsx.md)
- [`src/frontend/features/navigation/BranchContext.tsx`](BranchContext.tsx.md)
- [`src/frontend/features/navigation/useCodeMounts.ts`](useCodeMounts.ts.md)
- [`src/frontend/features/navigation/useFileRename.ts`](useFileRename.ts.md)
- [`src/frontend/features/navigation/useProjectActions.ts`](useProjectActions.ts.md)
- [`src/frontend/features/navigation/useWorkspaceDocuments.ts`](useWorkspaceDocuments.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/architecturePaths.ts`](../../lib/domain/architecturePaths.ts.md)
- [`src/frontend/lib/domain/files.ts`](../../lib/domain/files.ts.md)
- [`src/frontend/lib/domain/histories.ts`](../../lib/domain/histories.ts.md)
- [`src/frontend/lib/domain/projects.ts`](../../lib/domain/projects.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)

## Imported by

- [`src/frontend/features/navigation/Sidebar.tsx`](Sidebar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`directoryEntries`](#interface-directoryEntries) | function | ×1 | ×1 | Every mount and unmounted workspace of the Code section, with its archive state. | `src/frontend/features/navigation/workspaceTree.ts:389-394` |
| [`owningProject`](#interface-owningProject) | function | ×1 | ×1 | Slug of the project the file `path` belongs to: the one listing it (as an entry or inside a folder entry), else the one… | `src/frontend/features/navigation/workspaceTree.ts:95-102` |
| [`projectItems`](#interface-projectItems) | function | ×1 | ×1 | Project roots followed by the shared "general" root. | `src/frontend/features/navigation/workspaceTree.ts:105-140` |
| [`workspaceItems`](#interface-workspaceItems) | function | ×1 | ×1 | One tree of projects and code: `projectRoots` (projects, then "general") with the mount, unmounted and unused rows. | `src/frontend/features/navigation/workspaceTree.ts:265-285` |

<a id="interface-directoryEntries"></a>

**`directoryEntries`** · `src/frontend/features/navigation/workspaceTree.ts:389-394` · function · ×1 files · ×1 uses

```ts
export function directoryEntries({ rootTreeData, unmounted, pending, archived }: CodeTreeContext): ArchiveEntry[]
```

Every mount and unmounted workspace of the Code section, with its archive state.

<a id="interface-owningProject"></a>

**`owningProject`** · `src/frontend/features/navigation/workspaceTree.ts:95-102` · function · ×1 files · ×1 uses

```ts
export function owningProject(path: string, documents: Record<string, ProjectDocument[]>, projects: ProjectListItem[], mounts: readonly string[]): string | null
```

Slug of the project the file `path` belongs to: the one listing it (as an entry or inside a folder entry), else the one whose linked folder holds it, null when none does.

<a id="interface-projectItems"></a>

**`projectItems`** · `src/frontend/features/navigation/workspaceTree.ts:105-140` · function · ×1 files · ×1 uses

```ts
export function projectItems(context: ProjectTreeContext): FileTreeItem<string>[]
```

Project roots followed by the shared "general" root.

<a id="interface-workspaceItems"></a>

**`workspaceItems`** · `src/frontend/features/navigation/workspaceTree.ts:265-285` · function · ×1 files · ×1 uses

```ts
export function workspaceItems(projectRoots: FileTreeItem<string>[], context: CodeTreeContext): FileTreeItem<string>[]
```

One tree of projects and code: `projectRoots` (projects, then "general") with the mount, unmounted and unused rows.
- A project with a linked mount is one root: its Chats, Canvases, Files, then the mount's Worktrees, Sessions and files
- Mounts without a visible project sit between the projects and "general"
