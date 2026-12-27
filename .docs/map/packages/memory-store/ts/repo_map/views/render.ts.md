# `packages/memory-store/ts/repo_map/views/render.ts`

Turns the repository index, directory and file views and single overviews into compact markdown for agents and people.

This is the text form of the map that a reader gets when asking for the index or for single paths, and the form in which a writer with an outdated overview version is shown the present one. It only formats: what a view contains is decided before it arrives here.

Consumes:
- Computed index and view data, already limited to the requested detail level, and a stored overview
- The note renderer's text and state markers for files

Provides:
- The index as an indented tree, each directory followed by its own files and descendants
- One markdown section per requested path, in request order; an unknown path is answered as unknown in its section
- One directory's whole overview under its name and summary line, which the full directory view does not repeat in the body
- The one location text of an interface row (`path:start-end`), shared with the rendered pages

Invariants:
- A view without interface rows renders exactly as if the key were absent, because the factory embeds this text
- A full file view renders as the note renderer does, followed by its interface rows when it has any, and a full directory view shows the overview's version: writers pass these back
- The output is never parsed

Facts:
- A directory's imports and importers and the import and use counts of interface rows are deliberately left out of the text; the data and the rendered pages still have them, and a full file view lists the file's imports and importers
- Directory markers are `?` unexplored and `!` stale; a directory has no check state
- The tree puts every path under an artificial `root` segment, because the tree renderer has no empty path for the root directory

## Directory

- [`packages/memory-store/ts/repo_map/views/`](../views.md)

## Imports

- [`packages/memory-store/ts/plugin-kit.ts`](../../plugin-kit.ts.md)
- [`packages/memory-store/ts/repo_map/notes/render.ts`](../notes/render.ts.md)
- [`packages/memory-store/ts/repo_map/notes/types.ts`](../notes/types.ts.md)
- [`packages/memory-store/ts/repo_map/pages/page.ts`](../pages/page.ts.md)
- [`packages/memory-store/ts/repo_map/types.ts`](../types.ts.md)
- [`packages/memory-store/ts/repo_map/views/types.ts`](types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/index.ts`](../index.ts.md)
- [`packages/memory-store/ts/repo_map/render/pages.ts`](../render/pages.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`renderMapViews`](#interface-renderMapViews) | function | ×2 | ×1 | Each entry in order, separated by a blank line; each shows exactly what its detail level holds. | `packages/memory-store/ts/repo_map/views/render.ts:222-224` |
| [`interfaceLocation`](#interface-interfaceLocation) | function | ×1 | ×2 | Where a row is defined: `&lt;path>:&lt;start>-&lt;end>` across lines, `&lt;path>:&lt;line>` on one, `&lt;path>` without a line; also the… | `packages/memory-store/ts/repo_map/views/render.ts:133-137` |
| [`renderOverview`](#interface-renderOverview) | function | ×1 | ×0 | A directory's whole overview under its name and summary line. | `packages/memory-store/ts/repo_map/views/render.ts:188-191` |
| [`renderRepositoryIndex`](#interface-renderRepositoryIndex) | function | ×1 | ×0 | The index as a tree: its top directory first, named by its full path, each directory under its parent, its own files… | `packages/memory-store/ts/repo_map/views/render.ts:123-127` |

<a id="interface-renderMapViews"></a>

**`renderMapViews`** · `packages/memory-store/ts/repo_map/views/render.ts:222-224` · function · ×2 files · ×1 uses

```ts
export function renderMapViews(entries: MapViewEntry[]): string
```

Each entry in order, separated by a blank line; each shows exactly what its detail level holds.

<a id="interface-interfaceLocation"></a>

**`interfaceLocation`** · `packages/memory-store/ts/repo_map/views/render.ts:133-137` · function · ×1 files · ×2 uses

```ts
export function interfaceLocation(row: Pick<FileInterface, "path" | "line" | "endLine">): string
```

Where a row is defined: `<path>:<start>-<end>` across lines, `<path>:<line>` on one, `<path>` without a line; also the location of ts/render/pages.ts.

<a id="interface-renderOverview"></a>

**`renderOverview`** · `packages/memory-store/ts/repo_map/views/render.ts:188-191` · function · ×1 files · ×0 uses

```ts
export function renderOverview(directory: DirectoryPath, overview: Overview): string
```

A directory's whole overview under its name and summary line.

<a id="interface-renderRepositoryIndex"></a>

**`renderRepositoryIndex`** · `packages/memory-store/ts/repo_map/views/render.ts:123-127` · function · ×1 files · ×0 uses

```ts
export function renderRepositoryIndex(index: RepositoryIndex): string
```

The index as a tree: its top directory first, named by its full path, each directory under its parent, its own files
right below it. The top is the root, or the directory a subtree starts at.
