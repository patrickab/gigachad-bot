# `packages/memory-store/ts/repo_map/notes/render.ts`

Turns a file note into compact markdown for agents and for the rendered map pages people read.

Consumes:
- A file read whole with its note, state and import links, or only its state, note and earlier path

Provides:
- A file's state with its reason and its written note, to stand below a heading; with the content hash, imports and importers added for the full view
- The note's text alone, without anything about its state, for a file's rendered page and the agents that check notes
- The state markers of a file (? unexplored, ! stale, ~ check, none for current) shared by the module map and the map views; the markers of directories are defined elsewhere
- The list parts of a note with their headings and order, from which note storage, write checks and the views scouts get take those parts

Invariants:
- Pure: no file access
- The renderings with state leave out path, summary and entry line: the heading above them must show these, or a writer does not see the whole text a rewrite replaces
- The note's text alone does include the entry line

Facts:
- The content hash is printed, in the full rendering only, because a writer has to pass it back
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
| [`NOTE_LISTS`](#interface-NOTE_LISTS) | constant | ×4 | ×5 | The list parts of a note with their headings, in the order they are shown. | `packages/memory-store/ts/repo_map/notes/render.ts:18-24` |
| [`noteLines`](#interface-noteLines) | function | ×2 | ×2 | The whole text of a note as lines, without its version or the file's state. | `packages/memory-store/ts/repo_map/notes/render.ts:32-35` |
| [`renderNote`](#interface-renderNote) | function | ×1 | ×1 | `renderWrittenNote` with the content hash, the imports and the importers. | `packages/memory-store/ts/repo_map/notes/render.ts:89-97` |
| [`renderWrittenNote`](#interface-renderWrittenNote) | function | ×1 | ×1 | What is written about a file, for below a heading that shows path, summary and entry: state with reason, and note. | `packages/memory-store/ts/repo_map/notes/render.ts:84-86` |
| [`stateMarker`](#interface-stateMarker) | function | ×1 | ×1 | The marker of a state: `?` unexplored, `!` stale, `~` check, empty for current. | `packages/memory-store/ts/repo_map/notes/render.ts:27-29` |

<a id="interface-NOTE_LISTS"></a>

**`NOTE_LISTS`** · `packages/memory-store/ts/repo_map/notes/render.ts:18-24` · constant · ×4 files · ×5 uses

```ts
export const NOTE_LISTS: ReadonlyArray<[heading: string, key: "consumes" | "provides" | "invariants" | "state" | "facts"]>
```

The list parts of a note with their headings, in the order they are shown.

<a id="interface-noteLines"></a>

**`noteLines`** · `packages/memory-store/ts/repo_map/notes/render.ts:32-35` · function · ×2 files · ×2 uses

```ts
export function noteLines(note: FileNote): string[]
```

The whole text of a note as lines, without its version or the file's state.

<a id="interface-renderNote"></a>

**`renderNote`** · `packages/memory-store/ts/repo_map/notes/render.ts:89-97` · function · ×1 files · ×1 uses

```ts
export function renderNote(read: NoteRead): string
```

`renderWrittenNote` with the content hash, the imports and the importers.

<a id="interface-renderWrittenNote"></a>

**`renderWrittenNote`** · `packages/memory-store/ts/repo_map/notes/render.ts:84-86` · function · ×1 files · ×1 uses

```ts
export function renderWrittenNote(state: NoteState): string
```

What is written about a file, for below a heading that shows path, summary and entry: state with reason, and note.

<a id="interface-stateMarker"></a>

**`stateMarker`** · `packages/memory-store/ts/repo_map/notes/render.ts:27-29` · function · ×1 files · ×1 uses

```ts
export function stateMarker(status: FileStatus): string
```

The marker of a state: `?` unexplored, `!` stale, `~` check, empty for current.
