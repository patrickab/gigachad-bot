# `packages/memory-store/ts/repo_map/notes/render.ts`

Turns a file note into compact markdown for agents and for the rendered map pages people read.

Consumes:
- A file read whole with its note, state and import links

Provides:
- A file's full note page: state with its reason, content hash, note, imports and importers
- The note's text alone, without anything about its state, for a file's rendered page and the agents that check notes
- The state markers of a file (? unexplored, ! stale, ~ check, none for current) shared by the module map and the map views; the markers of directories are defined elsewhere
- The list parts of a note with their headings and order, from which note storage, write checks and the views scouts get take those parts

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
- [`packages/memory-store/ts/repo_map/notes/versions.ts`](versions.ts.md)
- [`packages/memory-store/ts/repo_map/notes/write.ts`](write.ts.md)
- [`packages/memory-store/ts/repo_map/render/pages.ts`](../render/pages.ts.md)
- [`packages/memory-store/ts/repo_map/scouting/directory-views.ts`](../scouting/directory-views.ts.md)
- [`packages/memory-store/ts/repo_map/views/render.ts`](../views/render.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/wiki-lib.ts`](../visualize/client/wiki-lib.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`NOTE_LISTS`](#interface-NOTE_LISTS) | constant | ×4 | ×5 | The list parts of a note with their headings, in the order they are shown. | `packages/memory-store/ts/repo_map/notes/render.ts:15-21` |
| [`noteLines`](#interface-noteLines) | function | ×2 | ×2 | The whole text of a note as lines, without its version or the file's state. | `packages/memory-store/ts/repo_map/notes/render.ts:29-39` |
| [`renderNote`](#interface-renderNote) | function | ×1 | ×1 | One file read whole as markdown: path, state with reason, content hash, note, imports and importers. | `packages/memory-store/ts/repo_map/notes/render.ts:79-87` |
| [`stateMarker`](#interface-stateMarker) | function | ×1 | ×1 | The marker of a state: `?` unexplored, `!` stale, `~` check, empty for current. | `packages/memory-store/ts/repo_map/notes/render.ts:24-26` |

<a id="interface-NOTE_LISTS"></a>

**`NOTE_LISTS`** · `packages/memory-store/ts/repo_map/notes/render.ts:15-21` · constant · ×4 files · ×5 uses

```ts
export const NOTE_LISTS: ReadonlyArray<[heading: string, key: "consumes" | "provides" | "invariants" | "state" | "facts"]>
```

The list parts of a note with their headings, in the order they are shown.

<a id="interface-noteLines"></a>

**`noteLines`** · `packages/memory-store/ts/repo_map/notes/render.ts:29-39` · function · ×2 files · ×2 uses

```ts
export function noteLines(note: FileNote): string[]
```

The whole text of a note as lines, without its version or the file's state.

<a id="interface-renderNote"></a>

**`renderNote`** · `packages/memory-store/ts/repo_map/notes/render.ts:79-87` · function · ×1 files · ×1 uses

```ts
export function renderNote(read: NoteRead): string
```

One file read whole as markdown: path, state with reason, content hash, note, imports and importers.

<a id="interface-stateMarker"></a>

**`stateMarker`** · `packages/memory-store/ts/repo_map/notes/render.ts:24-26` · function · ×1 files · ×1 uses

```ts
export function stateMarker(status: FileStatus): string
```

The marker of a state: `?` unexplored, `!` stale, `~` check, empty for current.
