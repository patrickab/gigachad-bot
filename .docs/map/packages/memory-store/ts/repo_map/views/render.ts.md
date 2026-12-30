# `packages/memory-store/ts/repo_map/views/render.ts`

Turns the map's index, views, overviews and file usages into compact markdown for agents and people.

This is the text form of the map that a reader gets when asking for the index, for single paths or for who uses a file, and the form in which a writer whose overview write was refused can be shown the version its tree has. It only formats: what a view or a usage contains is decided before it arrives here.

Consumes:
- Computed index and view data, whose present keys alone decide what is printed, and a stored overview
- The computed usage of files: who uses each export, who imports the file whole and which tests load it
- The note renderer's text and state markers for files

Provides:
- The index as an indented tree, each directory followed by its own files and descendants
- One markdown section per requested path, in request order; an unknown path is answered as unknown in its section
- A directory line carries its folder ID (a short name for its path) in brackets, a file view's heading that of its directory; an overview rendered alone carries none
- A reduced file view prints the state with its reason and the whole written note; a full one adds content hash, imports, importers and interfaces
- A full directory view lists overview, subdirectories, files, test directories, entry points, imports from, imported by and interfaces
- A section for a test file or test directory that says the map leaves tests out
- The usage of files, with production users and tests apart, exports with the same users in one block, headed by what reading imports cannot see; a path without usage data is said to be no source file of the tree
- One directory's whole overview under its name and summary line, which the directory views do not repeat in the body
- An overview shown under a renamed directory says which path it is carried from
- The one location text of an interface row (`path:start-end`), shared with the rendered pages

Invariants:
- A view without interface rows renders exactly as if the key were absent, because the factory embeds this text
- A full file view shows the content hash, and a reduced or full directory view the overview's version: writers pass these back
- The output is never parsed

Facts:
- A view renders by the keys it holds, not by a level: a reduced directory view whose caller sets `files` gets those listed under its overview
- The import and use counts of interface rows are left out of the text
- Directory markers are `?` unexplored and `!` stale; a directory has no check state
- The tree shows the root directory as the tree renderer's labelled root node
- Interface rows are not column-aligned because padding was up to 40 % of a long view
- An empty list of users reads `none found`, not unused, since a use can be invisible to imports

## Directory

- [`packages/memory-store/ts/repo_map/views/`](../views.md)

## Imports

- [`packages/memory-store/ts/plugin-kit.ts`](../../plugin-kit.ts.md)
- [`packages/memory-store/ts/repo_map/module-map/tree.ts`](../module-map/tree.ts.md)
- [`packages/memory-store/ts/repo_map/notes/render.ts`](../notes/render.ts.md)
- [`packages/memory-store/ts/repo_map/notes/types.ts`](../notes/types.ts.md)
- [`packages/memory-store/ts/repo_map/pages/page.ts`](../pages/page.ts.md)
- [`packages/memory-store/ts/repo_map/paths.ts`](../paths.ts.md)
- [`packages/memory-store/ts/repo_map/types.ts`](../types.ts.md)
- [`packages/memory-store/ts/repo_map/usage.ts`](../usage.ts.md)
- [`packages/memory-store/ts/repo_map/views/types.ts`](types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/index.ts`](../index.ts.md)
- [`packages/memory-store/ts/repo_map/render/pages.ts`](../render/pages.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`renderMapViews`](#interface-renderMapViews) | function | ×2 | ×1 |  | `packages/memory-store/ts/repo_map/views/render.ts:239-241` |
| [`interfaceLocation`](#interface-interfaceLocation) | function | ×1 | ×2 | `&lt;path>:&lt;start>-&lt;end>` across lines, `&lt;path>:&lt;line>` on one, `&lt;path>` without a line. | `packages/memory-store/ts/repo_map/views/render.ts:123-127` |
| [`renderFileUsages`](#interface-renderFileUsages) | function | ×1 | ×0 | The usage of `paths` as text, in their order; a path without an entry is said to be no source file of the tree. | `packages/memory-store/ts/repo_map/views/render.ts:281-287` |
| [`renderOverview`](#interface-renderOverview) | function | ×1 | ×0 |  | `packages/memory-store/ts/repo_map/views/render.ts:175-178` |
| [`renderRepositoryIndex`](#interface-renderRepositoryIndex) | function | ×1 | ×0 | The index as a tree below the root, or below the directory a subtree starts at, named by its full path. | `packages/memory-store/ts/repo_map/views/render.ts:113-117` |

<a id="interface-renderMapViews"></a>

**`renderMapViews`** · `packages/memory-store/ts/repo_map/views/render.ts:239-241` · function · ×2 files · ×1 uses

```ts
export function renderMapViews(entries: MapViewEntry[]): string
```

<a id="interface-interfaceLocation"></a>

**`interfaceLocation`** · `packages/memory-store/ts/repo_map/views/render.ts:123-127` · function · ×1 files · ×2 uses

```ts
export function interfaceLocation(row: Pick<FileInterface, "path" | "line" | "endLine">): string
```

`<path>:<start>-<end>` across lines, `<path>:<line>` on one, `<path>` without a line.

<a id="interface-renderFileUsages"></a>

**`renderFileUsages`** · `packages/memory-store/ts/repo_map/views/render.ts:281-287` · function · ×1 files · ×0 uses

```ts
export function renderFileUsages(paths: readonly string[], usages: ReadonlyMap<string, FileUsage>): string
```

The usage of `paths` as text, in their order; a path without an entry is said to be no source file of the tree.

<a id="interface-renderOverview"></a>

**`renderOverview`** · `packages/memory-store/ts/repo_map/views/render.ts:175-178` · function · ×1 files · ×0 uses

```ts
export function renderOverview(directory: DirectoryPath, overview: Overview): string
```

<a id="interface-renderRepositoryIndex"></a>

**`renderRepositoryIndex`** · `packages/memory-store/ts/repo_map/views/render.ts:113-117` · function · ×1 files · ×0 uses

```ts
export function renderRepositoryIndex(index: RepositoryIndex): string
```

The index as a tree below the root, or below the directory a subtree starts at, named by its full path.
