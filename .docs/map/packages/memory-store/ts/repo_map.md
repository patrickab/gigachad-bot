# `packages/memory-store/ts/repo_map`

The repository map: describes what each file and directory of a repository is for, as a library, command and viewer.

The map gives people and agents a way to find the code a task concerns without reading everything. It combines what can be computed from the source, such as imports and definitions, with written texts: a note per file and an overview per directory. These texts are stored outside the repository, in one store shared by all worktrees of a repository. Every version is kept. A read shows of a file's notes the newest one that fits the tree read, else the newest of all, and of a directory's overviews the one that differs from the tree in the fewest points, the newest of those on a tie; a text that does not fit is marked stale. A note fits when it was written for the content the file has. An overview fits while its directory holds the same files, header comments, subdirectories and subdirectory overviews as when it was written; code that changes below an unchanged header marks no overview. A note follows a file moved without a change of content, and an overview follows a directory that git's history shows as renamed.

A read of the whole map takes the files from git, analyses their source and attaches the stored notes and overviews with their state. From this the views are computed, on which the text output, the markdown pages in `.docs` and the browser viewer build; test files and test directories, which the map leaves out, have views of their own without notes. A reader may name a directory by its folder ID, a short hash of its path that is never stored; `map-addresses.ts` turns IDs and paths into full paths before a read, and says where the files of a directory that is gone lie now. Texts are written through the library, which refuses a note when its file changed since the writer read it, and an overview when another version already fits the writer's checkout or the version the writer names is none of the directory's, or for a whole repository by the populate command: it has agents write them, has other agents check them against the source and, on request, has agents search the code for problems. The same import analysis also selects the tests a change can affect (`affected-tests.ts`, run as `repo-map affected-tests`), counting as imported the setup files that Python, pytest and vitest load by name and those a bun or vitest configuration names (`test-setups.ts`). It answers "all" for a changed path the import graph cannot judge or a test configuration whose setup files cannot be told, takes documentation files to affect nothing, and misses tests that reach code without a resolved import. On the same import graph `usage.ts` answers, without storing it, who uses each export of a file and which tests load the file.

## Boundaries

- Other packages import the map only through `index.ts`; anything it does not export is internal (`../../package.json`)
- The library entry neither exports nor loads the browser viewer, and it offers neither the populate command nor the affected-tests selection
- All git commands run in `git.ts`, which never changes a repository's index, working tree or refs; the viewer also looks at the git index file itself to notice changes
- `paths.ts` needs no Node or Bun at run time, because the viewer's browser code imports it

## Where to change

- Change how a moved file keeps its note or a renamed directory its overview: `packages/memory-store/ts/repo_map/folder-moves.ts`, `packages/memory-store/ts/repo_map/notes/read.ts`, `packages/memory-store/ts/repo_map/pages/overviews.ts`
- Support another programming language: `packages/memory-store/ts/repo_map/affected-tests.ts`, `packages/memory-store/ts/repo_map/analysis/languages`
- Change when a note or an overview counts as stale: `packages/memory-store/ts/repo_map/notes`, `packages/memory-store/ts/repo_map/pages`
- Change the rules agents follow when writing notes and overviews: `packages/memory-store/ts/repo_map/notes`
- Change which files belong to the map: `packages/memory-store/ts/repo_map/module-map`
- Change where a repository's map is stored: `packages/memory-store/ts/repo_map/git.ts`, `packages/memory-store/ts/repo_map/store.ts`

## Parent

- [`packages/memory-store/ts/`](../ts.md)

## Contents

| Name                                                 | Description |
| ---------------------------------------------------- | --- |
| [`analysis/`](repo_map/analysis.md)                  | Source code analysis of repo-map: finds what each file defines, what it imports and which files those imports mean. |
| [`checks/`](repo_map/checks.md)                      | Has agents check the map's notes and overviews against the source, and remembers what they checked and corrected. |
| [`cli/`](repo_map/cli.md)                            | The subcommands of the `repo-map` command line tool: view, render and populate a map, or list affected tests. |
| [`deploy/`](repo_map/deploy.md)                      | Service and launch script that keep the map viewer running permanently on a host, reachable over Tailscale. |
| [`explore/`](repo_map/explore.md)                    | Runs agents that explore a repository for problems and check what was found, and remembers their jobs across aborts. |
| [`module-map/`](repo_map/module-map.md)              | Decides which files belong to a repository's map and reads the comment line at the top of each. |
| [`notes/`](repo_map/notes.md)                        | Reads, checks and stores the notes that describe each file of a repository, and decides whether a note is still valid. |
| [`pages/`](repo_map/pages.md)                        | Checks and stores the overview of each directory, and decides which version is shown and when it is out of date. |
| [`populate/`](repo_map/populate.md)                  | The `repo-map populate` command: has agents write and check a repository's map and, on request, explore its code. |
| [`render/`](repo_map/render.md)                      | Writes a repository's map as linked markdown pages, by default into its `.docs` folder. |
| [`scouting/`](repo_map/scouting.md)                  | The shared kit for giving work to scouts, the read-only agents that write, check and explore a repository's map. |
| [`views/`](repo_map/views.md)                        | Computes what the map shows for the whole repository, a directory, a file or a test path, and formats it as text. |
| [`visualize/`](repo_map/visualize.md)                | The map viewer: a web page for browsing repository maps, served locally or saved as a copy that opens from disk. |
| [`DECISIONS.md`](repo_map/DECISIONS.md.md)           | Generated log of design decisions for the repository map, the memory store and the agent factory, with reasons. |
| [`README.md`](repo_map/README.md.md)                 | Reference manual of the repository map: storage, note and overview rules, library, commands, viewer and setup. |
| [`affected-tests.ts`](repo_map/affected-tests.ts.md) | Decides which test files a set of changed files can affect, or answers that all tests must run and why. |
| [`cli.ts`](repo_map/cli.ts.md)                       | Entry point of the `repo-map` command: picks the subcommand to run, or opens the map viewer. |
| [`file-reads.ts`](repo_map/file-reads.ts.md)         | Records which files a piece of work reads, so that its result can be kept until one of them changes. |
| [`folder-ids.ts`](repo_map/folder-ids.ts.md)         | Short IDs for directories: the start of the sha256 of a directory's path, one length for all directories of a tree. IDs… |
| [`folder-moves.ts`](repo_map/folder-moves.ts.md)     | Answers from git's history where the files of directories that no longer exist lie now, and which directory a present… |
| [`git.ts`](repo_map/git.ts.md)                       | All git access of the repository map: lists files, reads them at a commit and finds what changed, moved or vanished. |
| [`index.ts`](repo_map/index.ts.md)                   | Public library surface of the repository map: what other packages can import from it. |
| [`map-addresses.ts`](repo_map/map-addresses.ts.md)   | Turns what an agent names (a full path, a folder ID or `&lt;folder ID>/&lt;file name>`) into full paths of one tree. |
| [`paths.ts`](repo_map/paths.ts.md)                   | Helpers on repository-relative paths: parent and enclosing directories, and an ordering that ignores the locale. |
| [`store.ts`](repo_map/store.ts.md)                   | Finds where a repository's map is stored, remembers which repositories have one and reads its logs safely. |
| [`test-setups.ts`](repo_map/test-setups.ts.md)       | Finds which files bun and vitest configurations load for a test run and adds them to the import graph. |
| [`types.ts`](repo_map/types.ts.md)                   | Shared data shapes of directory overviews, and the repository map's own error type with its codes. |
| [`usage.ts`](repo_map/usage.ts.md)                   | Answers who uses a file: its importers, the users of each name it offers and the tests that load it. |

## Entry points

- [`packages/memory-store/ts/repo_map/cli.ts`](repo_map/cli.ts.md) — The `repo-map` command line

## Imports from

- [`packages/memory-store/ts/`](../ts.md)
- [`src/frontend/lib/repo-map/`](../../../src/frontend/lib/repo-map.md)

## Imported by

- [`src/frontend/lib/repo-map/`](../../../src/frontend/lib/repo-map.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FileState`](repo_map/notes/types.ts.md#interface-FileState) | type | ×8 | ×11 |  | `packages/memory-store/ts/repo_map/notes/types.ts:5` |
| [`MapGraph`](repo_map/visualize/types.ts.md#interface-MapGraph) | interface | ×8 | ×11 |  | `packages/memory-store/ts/repo_map/visualize/types.ts:35-45` |
| [`NodePage`](repo_map/visualize/types.ts.md#interface-NodePage) | type | ×5 | ×7 | A node's map view at detail "full" without folder IDs: `full` and `interfaces` are present. | `packages/memory-store/ts/repo_map/visualize/types.ts:56` |
| [`ExplorerEvent`](repo_map/visualize/types.ts.md#interface-ExplorerEvent) | type | ×4 | ×5 |  | `packages/memory-store/ts/repo_map/visualize/types.ts:98-108` |
| [`SelectionSource`](repo_map/visualize/types.ts.md#interface-SelectionSource) | type | ×4 | ×3 | Who changed the selection; the canvas moves its camera for every source but "canvas". | `packages/memory-store/ts/repo_map/visualize/types.ts:96` |
| [`DirectoryPage`](repo_map/visualize/types.ts.md#interface-DirectoryPage) | type | ×3 | ×2 |  | `packages/memory-store/ts/repo_map/visualize/types.ts:53` |
| [`FileInterface`](repo_map/notes/types.ts.md#interface-FileInterface) | interface | ×3 | ×1 | A name a file offers, exported or imported by another file, with its importers. | `packages/memory-store/ts/repo_map/notes/types.ts:106-130` |
| [`MapNode`](repo_map/visualize/types.ts.md#interface-MapNode) | type | ×3 | ×5 |  | `packages/memory-store/ts/repo_map/visualize/types.ts:26` |
| [`SearchIndex`](repo_map/visualize/types.ts.md#interface-SearchIndex) | interface | ×3 | ×2 |  | `packages/memory-store/ts/repo_map/visualize/types.ts:66-70` |
| [`FileNode`](repo_map/visualize/types.ts.md#interface-FileNode) | interface | ×2 | ×1 |  | `packages/memory-store/ts/repo_map/visualize/types.ts:16-20` |
| [`SearchEntry`](repo_map/visualize/types.ts.md#interface-SearchEntry) | interface | ×2 | ×3 |  | `packages/memory-store/ts/repo_map/visualize/types.ts:58-64` |
| [`MapEdge`](repo_map/visualize/types.ts.md#interface-MapEdge) | interface | ×1 | ×0 |  | `packages/memory-store/ts/repo_map/visualize/types.ts:28-33` |

**`FileState`** · `packages/memory-store/ts/repo_map/notes/types.ts:5` · type · ×8 files · ×11 uses

```ts
export type FileState
```

**`MapGraph`** · `packages/memory-store/ts/repo_map/visualize/types.ts:35-45` · interface · ×8 files · ×11 uses

```ts
export interface MapGraph
```

**`NodePage`** · `packages/memory-store/ts/repo_map/visualize/types.ts:56` · type · ×5 files · ×7 uses

```ts
export type NodePage
```

A node's map view at detail "full" without folder IDs: `full` and `interfaces` are present.

**`ExplorerEvent`** · `packages/memory-store/ts/repo_map/visualize/types.ts:98-108` · type · ×4 files · ×5 uses

```ts
export type ExplorerEvent
```

**`SelectionSource`** · `packages/memory-store/ts/repo_map/visualize/types.ts:96` · type · ×4 files · ×3 uses

```ts
export type SelectionSource
```

Who changed the selection; the canvas moves its camera for every source but "canvas".

**`DirectoryPage`** · `packages/memory-store/ts/repo_map/visualize/types.ts:53` · type · ×3 files · ×2 uses

```ts
export type DirectoryPage
```

**`FileInterface`** · `packages/memory-store/ts/repo_map/notes/types.ts:106-130` · interface · ×3 files · ×1 uses

```ts
export interface FileInterface
```

A name a file offers, exported or imported by another file, with its importers.

**`MapNode`** · `packages/memory-store/ts/repo_map/visualize/types.ts:26` · type · ×3 files · ×5 uses

```ts
export type MapNode
```

**`SearchIndex`** · `packages/memory-store/ts/repo_map/visualize/types.ts:66-70` · interface · ×3 files · ×2 uses

```ts
export interface SearchIndex
```

**`FileNode`** · `packages/memory-store/ts/repo_map/visualize/types.ts:16-20` · interface · ×2 files · ×1 uses

```ts
export interface FileNode extends NodeBase
```

**`SearchEntry`** · `packages/memory-store/ts/repo_map/visualize/types.ts:58-64` · interface · ×2 files · ×3 uses

```ts
export interface SearchEntry
```

**`MapEdge`** · `packages/memory-store/ts/repo_map/visualize/types.ts:28-33` · interface · ×1 files · ×0 uses

```ts
export interface MapEdge
```
