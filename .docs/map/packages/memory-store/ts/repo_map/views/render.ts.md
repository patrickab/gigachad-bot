# `packages/memory-store/ts/repo_map/views/render.ts`

Turns the map's index, views, overviews and file usages into compact markdown for agents and people.

This is the text form of the map that a reader gets when asking for the index, for single paths or for who uses a file, and the form in which a writer whose overview write was refused can be shown the version its tree has. It only formats: what a view or a usage contains is decided before it arrives here.

Consumes:
- Computed index and view data, already limited to the requested detail level, and a stored overview
- The computed usage of files: who uses each export, who imports the file whole and which tests load it
- The note renderer's text and state markers for files

Provides:
- The index as an indented tree, each directory followed by its own files and descendants
- One markdown section per requested path, in request order; an unknown path is answered as unknown in its section
- A section for a test file or test directory that says the map leaves tests out, and in a full directory view the list of its test directories
- The usage of files, with production users and tests apart, exports with the same users in one block, headed by what reading imports cannot see; a path without usage data is said to be no source file of the tree
- One directory's whole overview under its name and summary line, which the full directory view does not repeat in the body
- The one location text of an interface row (`path:start-end`), shared with the rendered pages

Invariants:
- A view without interface rows renders exactly as if the key were absent, because the factory embeds this text
- A full file view renders as the note renderer does, followed by its interface rows when it has any, and a full directory view shows the overview's version: writers pass these back
- The output is never parsed

Facts:
- A directory's imports and importers and the import and use counts of interface rows are deliberately left out of the text; the data and the rendered pages still have them, and a full file view lists the file's imports and importers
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
| [`renderMapViews`](#interface-renderMapViews) | function | ×2 | ×1 |  | `packages/memory-store/ts/repo_map/views/render.ts:225-227` |
| [`interfaceLocation`](#interface-interfaceLocation) | function | ×1 | ×2 | `&lt;path>:&lt;start>-&lt;end>` across lines, `&lt;path>:&lt;line>` on one, `&lt;path>` without a line. | `packages/memory-store/ts/repo_map/views/render.ts:116-120` |
| [`renderFileUsages`](#interface-renderFileUsages) | function | ×1 | ×0 | The usage of `paths` as text, in their order; a path without an entry is said to be no source file of the tree. | `packages/memory-store/ts/repo_map/views/render.ts:267-273` |
| [`renderOverview`](#interface-renderOverview) | function | ×1 | ×0 |  | `packages/memory-store/ts/repo_map/views/render.ts:168-171` |
| [`renderRepositoryIndex`](#interface-renderRepositoryIndex) | function | ×1 | ×0 | The index as a tree below the root, or below the directory a subtree starts at, named by its full path. | `packages/memory-store/ts/repo_map/views/render.ts:106-110` |

<a id="interface-renderMapViews"></a>

**`renderMapViews`** · `packages/memory-store/ts/repo_map/views/render.ts:225-227` · function · ×2 files · ×1 uses

```ts
export function renderMapViews(entries: MapViewEntry[]): string
```

<a id="interface-interfaceLocation"></a>

**`interfaceLocation`** · `packages/memory-store/ts/repo_map/views/render.ts:116-120` · function · ×1 files · ×2 uses

```ts
export function interfaceLocation(row: Pick<FileInterface, "path" | "line" | "endLine">): string
```

`<path>:<start>-<end>` across lines, `<path>:<line>` on one, `<path>` without a line.

<a id="interface-renderFileUsages"></a>

**`renderFileUsages`** · `packages/memory-store/ts/repo_map/views/render.ts:267-273` · function · ×1 files · ×0 uses

```ts
export function renderFileUsages(paths: readonly string[], usages: ReadonlyMap<string, FileUsage>): string
```

The usage of `paths` as text, in their order; a path without an entry is said to be no source file of the tree.

<a id="interface-renderOverview"></a>

**`renderOverview`** · `packages/memory-store/ts/repo_map/views/render.ts:168-171` · function · ×1 files · ×0 uses

```ts
export function renderOverview(directory: DirectoryPath, overview: Overview): string
```

<a id="interface-renderRepositoryIndex"></a>

**`renderRepositoryIndex`** · `packages/memory-store/ts/repo_map/views/render.ts:106-110` · function · ×1 files · ×0 uses

```ts
export function renderRepositoryIndex(index: RepositoryIndex): string
```

The index as a tree below the root, or below the directory a subtree starts at, named by its full path.
