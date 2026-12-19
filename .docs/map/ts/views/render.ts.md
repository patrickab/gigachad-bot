# `ts/views/render.ts`

Renders the repository index and map views as compact markdown for agents and people.

Pure and never parsed. Output style matches the module map: nested bullets, ` — ` before the summary. Import information stays out of the text; agents ask ast-grep for it.

Consumes:
- View shapes (ts/views/types.ts)
- renderNote, stateMarker (ts/notes/render.ts)

Provides:
- renderRepositoryIndex, renderMapViews
- interfaceLocation (also used by ts/render/pages.ts)

Invariants:
- Directory markers: `?` unexplored, `!` stale, none current
- A full file view renders exactly as renderNote
- A full directory view shows no directory imports, importers or per-name import and use counts; the data keeps them
- Interface rows follow a view as aligned lines (location, name, kind, one-line signature, description); a view without rows renders as if the key were absent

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
| [`interfaceLocation`](#interface-interfaceLocation) | function | ×1 | ×2 | Where a row is defined: `&lt;path>:&lt;start>-&lt;end>` across lines, `&lt;path>:&lt;line>` on one, `&lt;path>` without a line; also the… | `ts/views/render.ts:99-103` |
| [`renderMapViews`](#interface-renderMapViews) | function | ×1 | ×0 | Each entry in order, separated by a blank line; each shows exactly what its detail level holds. | `ts/views/render.ts:184-186` |
| [`renderRepositoryIndex`](#interface-renderRepositoryIndex) | function | ×1 | ×0 | The index as a tree: the root first, each directory under its parent, its own files right below it. | `ts/views/render.ts:90-93` |

<a id="interface-interfaceLocation"></a>

**`interfaceLocation`** · `ts/views/render.ts:99-103` · function · ×1 files · ×2 uses

```ts
export function interfaceLocation(row: Pick<FileInterface, "path" | "line" | "endLine">): string
```

Where a row is defined: `<path>:<start>-<end>` across lines, `<path>:<line>` on one, `<path>` without a line; also the location of ts/render/pages.ts.

<a id="interface-renderMapViews"></a>

**`renderMapViews`** · `ts/views/render.ts:184-186` · function · ×1 files · ×0 uses

```ts
export function renderMapViews(entries: MapViewEntry[]): string
```

Each entry in order, separated by a blank line; each shows exactly what its detail level holds.

<a id="interface-renderRepositoryIndex"></a>

**`renderRepositoryIndex`** · `ts/views/render.ts:90-93` · function · ×1 files · ×0 uses

```ts
export function renderRepositoryIndex(index: RepositoryIndex): string
```

The index as a tree: the root first, each directory under its parent, its own files right below it.
