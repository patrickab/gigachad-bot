# `src/frontend/features/navigation/workspaceTree.ts`

Builds the rows of the sidebar's tree: projects with chats, canvases, files and plugins, and code folders with sessions.

It holds no state and calls no backend: the sidebar passes in the data and actions of its hooks, and this file decides which row exists, what it is called and what each click, drop or menu entry does. A project whose folder is mounted becomes one row that carries both. The rows of what the tab in front shows are marked afterwards, apart from building them.

Consumes:
- Results of the sidebar's hooks for documents, projects, branches, code mounts and renames, typed by those hooks
- The `folder` of each listed project, which the backend resolves
- The backend's `extraction_of` on a listed file, naming the PDF it was extracted from
- Pending undo-delete keys (`project:`, `document:`, `history:`, `root:`), by which rows about to be deleted are hidden
- Each project's plugins by project slug

Provides:
- The whole tree in order: projects, mounts without a visible project, the general scope, unmounted checkouts with sessions, unused checkouts
- Marking of given row ids as active and of one chat's row for its branches, keeping every other row, unless such a row lies below it, the same object
- The id of a plugin's row, which the caller needs to mark it
- Which project a file belongs to: the one listing it, else the one whose folder holds it
- Whether a mount's sections are open: the row of a project whose folder it is, else its own row
- The mounts and unmounted checkouts with their archive state, for the archive list

Invariants:
- The builders do not know what the tab in front shows: project, chat, canvas, file and plugin rows come unmarked
- Marking copies rows and never mutates them: the tree renders a row again only for another object
- A mount row's id stays its registered path, so switching worktrees keeps it expanded
- Disk row ids are absolute paths: the sidebar picks their expansion store by the leading `/`
- A project's folder is taken from the project list, never derived from the mounts here
- Files are hidden and deleted with a PDF only by `extraction_of`, never by name: a user's Markdown of the same name is their own
- The open-mount check repeats how mounts merge into project rows, so a change to that merging must change both

Facts:
- Rows of a closed folder inside a mount or LaTeX project folder are not built, only an empty list that marks it as expandable; the first level of the mount or LaTeX project folder itself is built even while it is closed
- The general scope shows only chats and canvases; files and plugins exist only under a project
- The plugins folder appears only for a project with an entry in the plugin list; a broken plugin's row shows its error as description
- An extraction has no row while its PDF is among the project's shown files; during the PDF's undo-delete window it shows as a row
- A mount dragged as a file reference is allowed only while it shows the clone itself, its path would be ambiguous otherwise
- A mount's diff and changelog open for the folder it shows now, which can be a worktree, while archiving and removing act on the registered path
- Stored project files have their own drag kind, so they drop on projects' files and code folders but never among chats or canvases
- On a row merging a project and a mount, the mount's archive action is left out: the row offers the project's archive and delete, and once the project is archived the mount shows as a row of its own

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
- [`src/frontend/features/navigation/useProjectActions.ts`](useProjectActions.ts.md)
- [`src/frontend/features/navigation/useWorkspaceDocuments.ts`](useWorkspaceDocuments.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/architecturePaths.ts`](../../lib/domain/architecturePaths.ts.md)
- [`src/frontend/lib/domain/files.ts`](../../lib/domain/files.ts.md)
- [`src/frontend/lib/domain/histories.ts`](../../lib/domain/histories.ts.md)
- [`src/frontend/lib/domain/projects.ts`](../../lib/domain/projects.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)

## Imported by

- [`src/frontend/features/navigation/SidebarBody.tsx`](SidebarBody.tsx.md)
- [`src/frontend/features/navigation/useCodeMounts.ts`](useCodeMounts.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`directoryEntries`](#interface-directoryEntries) | function | ×1 | ×1 | Every mount and every checkout with sessions outside them, with its archive state. | `src/frontend/features/navigation/workspaceTree.ts:376-381` |
| [`isMountOpen`](#interface-isMountOpen) | function | ×1 | ×1 | Whether an open row shows the sections of `mount`: the row of each project whose folder it is, else its own. | `src/frontend/features/navigation/workspaceTree.ts:91-96` |
| [`markRows`](#interface-markRows) | function | ×1 | ×1 | `items` with the rows of `activeIds` active, and with the chat `branchedChat` holding its path as `data`. | `src/frontend/features/navigation/workspaceTree.ts:106-116` |
| [`owningProject`](#interface-owningProject) | function | ×1 | ×1 | The slug of the project that lists the file `path` or a folder around it, else of the one whose own folder holds it. | `src/frontend/features/navigation/workspaceTree.ts:79-83` |
| [`pluginRowId`](#interface-pluginRowId) | constant | ×1 | ×1 | Id of the row of the project's plugin `name`. | `src/frontend/features/navigation/workspaceTree.ts:99` |
| [`projectItems`](#interface-projectItems) | function | ×1 | ×1 | Project roots followed by the shared "general" root, none marked as active: `markRows` does that. | `src/frontend/features/navigation/workspaceTree.ts:119-148` |
| [`workspaceItems`](#interface-workspaceItems) | function | ×1 | ×1 | The whole tree: projects, mounts without a visible project, "general", checkouts outside every mount, unused ones. | `src/frontend/features/navigation/workspaceTree.ts:254-274` |

<a id="interface-directoryEntries"></a>

**`directoryEntries`** · `src/frontend/features/navigation/workspaceTree.ts:376-381` · function · ×1 files · ×1 uses

```ts
export function directoryEntries({ rootTreeData, unmounted, pending, archived }: CodeTreeContext): ArchiveEntry[]
```

Every mount and every checkout with sessions outside them, with its archive state.

<a id="interface-isMountOpen"></a>

**`isMountOpen`** · `src/frontend/features/navigation/workspaceTree.ts:91-96` · function · ×1 files · ×1 uses

```ts
export function isMountOpen(mount: string, context: RowVisibility & Pick<FolderRowContext, "isExpanded">): boolean
```

Whether an open row shows the sections of `mount`: the row of each project whose folder it is, else its own.

<a id="interface-markRows"></a>

**`markRows`** · `src/frontend/features/navigation/workspaceTree.ts:106-116` · function · ×1 files · ×1 uses

```ts
export function markRows(items: FileTreeItem<string>[], activeIds: ReadonlySet<string>, branchedChat: string | null): FileTreeItem<string>[]
```

`items` with the rows of `activeIds` active, and with the chat `branchedChat` holding its path as `data`.

- Every other row, unless such a row lies below it, stays the same object, so the tree does not render it again

<a id="interface-owningProject"></a>

**`owningProject`** · `src/frontend/features/navigation/workspaceTree.ts:79-83` · function · ×1 files · ×1 uses

```ts
export function owningProject(path: string, documents: Record<string, ProjectDocument[]>, projects: ProjectListItem[]): string | null
```

The slug of the project that lists the file `path` or a folder around it, else of the one whose own folder holds it.

<a id="interface-pluginRowId"></a>

**`pluginRowId`** · `src/frontend/features/navigation/workspaceTree.ts:99` · constant · ×1 files · ×1 uses

```ts
export const pluginRowId
```

Id of the row of the project's plugin `name`.

<a id="interface-projectItems"></a>

**`projectItems`** · `src/frontend/features/navigation/workspaceTree.ts:119-148` · function · ×1 files · ×1 uses

```ts
export function projectItems(context: ProjectTreeContext): FileTreeItem<string>[]
```

Project roots followed by the shared "general" root, none marked as active: `markRows` does that.

<a id="interface-workspaceItems"></a>

**`workspaceItems`** · `src/frontend/features/navigation/workspaceTree.ts:254-274` · function · ×1 files · ×1 uses

```ts
export function workspaceItems(projectRoots: FileTreeItem<string>[], context: CodeTreeContext): FileTreeItem<string>[]
```

The whole tree: projects, mounts without a visible project, "general", checkouts outside every mount, unused ones.

- A project whose folder is mounted is one root with the sections and files of both
