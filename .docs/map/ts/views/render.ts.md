# `ts/views/render.ts`

Renders the repository index and map views as compact markdown for agents and people.

Pure and never parsed. The index renders through memory-store's tree render, the same nested-bullet format as the module map; this file decides only order, labels and descriptors. Import information stays out of the text; agents ask ast-grep for it.

Consumes:
- View shapes (ts/views/types.ts)
- renderNote, stateMarker (ts/notes/render.ts)
- renderTree and TreeNode (memory-store, contract memory-store-tree-sync-log)

Provides:
- renderRepositoryIndex, renderMapViews
- interfaceLocation (also used by ts/render/pages.ts)

Invariants:
- Index tree paths carry one extra leading segment, so the root title line sits one level above the top-level directories and the root's files
- Index order: directories parent first by path segments, each directory's own files right below it
- A file's entry suffix ends its line: after the descriptor, or after the name when marker and summary are empty
- Directory markers: `?` unexplored, `!` stale, none current
- A full file view renders exactly as renderNote
- A full directory view shows no directory imports, importers or per-name import and use counts; the data keeps them
- Interface rows follow a view as aligned lines (location, name, kind, one-line signature, description); a view without rows renders as if the key were absent

Facts:
- An index without directories renders as "" (renderTree gives no line), where the earlier code gave "\n"; a read always holds the root directory

## Directory

- [`ts/views/`](../views.md)

## Imports

- [`ts/notes/render.ts`](../notes/render.ts.md)
- [`ts/notes/types.ts`](../notes/types.ts.md)
- [`ts/types.ts`](../types.ts.md)
- [`ts/views/types.ts`](types.ts.md)

## Imported by

- [`ts/index.ts`](../index.ts.md)
- [`ts/render/pages.ts`](../render/pages.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`interfaceLocation`](#interface-interfaceLocation) | function | ×1 | ×2 | Where a row is defined: `&lt;path>:&lt;start>-&lt;end>` across lines, `&lt;path>:&lt;line>` on one, `&lt;path>` without a line; also the… | `ts/views/render.ts:124-128` |
| [`renderMapViews`](#interface-renderMapViews) | function | ×1 | ×0 | Each entry in order, separated by a blank line; each shows exactly what its detail level holds. | `ts/views/render.ts:209-211` |
| [`renderRepositoryIndex`](#interface-renderRepositoryIndex) | function | ×1 | ×0 | The index as a tree: the root first, each directory under its parent, its own files right below it. | `ts/views/render.ts:115-118` |

<a id="interface-interfaceLocation"></a>

**`interfaceLocation`** · `ts/views/render.ts:124-128` · function · ×1 files · ×2 uses

```ts
export function interfaceLocation(row: Pick<FileInterface, "path" | "line" | "endLine">): string
```

Where a row is defined: `<path>:<start>-<end>` across lines, `<path>:<line>` on one, `<path>` without a line; also the location of ts/render/pages.ts.

<a id="interface-renderMapViews"></a>

**`renderMapViews`** · `ts/views/render.ts:209-211` · function · ×1 files · ×0 uses

```ts
export function renderMapViews(entries: MapViewEntry[]): string
```

Each entry in order, separated by a blank line; each shows exactly what its detail level holds.

<a id="interface-renderRepositoryIndex"></a>

**`renderRepositoryIndex`** · `ts/views/render.ts:115-118` · function · ×1 files · ×0 uses

```ts
export function renderRepositoryIndex(index: RepositoryIndex): string
```

The index as a tree: the root first, each directory under its parent, its own files right below it.
