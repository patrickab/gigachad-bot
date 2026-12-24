# `packages/memory-store/ts/repo_map/notes/render.ts`

Turns a file note into compact markdown for agents and for the rendered map pages people read.

Consumes:
- A file read whole with its note, state and import links

Provides:
- A file's full note page: state with its reason, content hash, note, imports and importers
- The note's text alone, without anything about its state, so a directory page can indent it under its own state line
- The state markers of a file (? unexplored, ! stale, ~ check, none for current) shared by the module map, the pages and the map views; the map rendered to files and the markers of directories define their own

Invariants:
- Pure: no file access
- The entry line is always shown when a note has one, so a writer sees the whole text a rewrite replaces

Facts:
- The content hash is printed because a writer has to pass it back
- A note that follows a moved file names the earlier path it is stored under and says that a confirm stores it under the new one

## Directory

- [`packages/memory-store/ts/repo_map/notes/`](../notes.md)

## Imports

- [`packages/memory-store/ts/repo_map/notes/types.ts`](types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/checks/check-pass.ts`](../checks/check-pass.ts.md)
- [`packages/memory-store/ts/repo_map/index.ts`](../index.ts.md)
- [`packages/memory-store/ts/repo_map/module-map/render.ts`](../module-map/render.ts.md)
- [`packages/memory-store/ts/repo_map/pages/render.ts`](../pages/render.ts.md)
- [`packages/memory-store/ts/repo_map/render/pages.ts`](../render/pages.ts.md)
- [`packages/memory-store/ts/repo_map/views/render.ts`](../views/render.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`noteLines`](#interface-noteLines) | function | ×3 | ×3 | The note's text alone as lines: summary, entry, description, each non-empty list under its heading. | `packages/memory-store/ts/repo_map/notes/render.ts:38-48` |
| [`stateMarker`](#interface-stateMarker) | function | ×3 | ×3 | The marker of a state: `?` unexplored, `!` stale, `~` check, empty for current. | `packages/memory-store/ts/repo_map/notes/render.ts:33-35` |
| [`renderNote`](#interface-renderNote) | function | ×2 | ×1 | One file read whole as markdown: path, state with reason, content hash, note, imports and importers. | `packages/memory-store/ts/repo_map/notes/render.ts:88-96` |

<a id="interface-noteLines"></a>

**`noteLines`** · `packages/memory-store/ts/repo_map/notes/render.ts:38-48` · function · ×3 files · ×3 uses

```ts
export function noteLines(note: FileNote): string[]
```

The note's text alone as lines: summary, entry, description, each non-empty list under its heading.

<a id="interface-stateMarker"></a>

**`stateMarker`** · `packages/memory-store/ts/repo_map/notes/render.ts:33-35` · function · ×3 files · ×3 uses

```ts
export function stateMarker(status: FileStatus): string
```

The marker of a state: `?` unexplored, `!` stale, `~` check, empty for current.

<a id="interface-renderNote"></a>

**`renderNote`** · `packages/memory-store/ts/repo_map/notes/render.ts:88-96` · function · ×2 files · ×1 uses

```ts
export function renderNote(read: NoteRead): string
```

One file read whole as markdown: path, state with reason, content hash, note, imports and importers.
