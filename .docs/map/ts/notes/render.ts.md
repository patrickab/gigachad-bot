# `ts/notes/render.ts`

Renders file notes and state markers as compact markdown for agents and the CLI.

Pure, no I/O. It is the one home of the state markers the module map and directory pages share.

Consumes:
- NoteRead, FileNote, FileStatus (ts/notes/types.ts)

Provides:
- renderNote, noteLines, stateMarker

Invariants:
- Markers: `?` unexplored, `!` stale, `~` check, empty current
- noteLines includes the entry line when present and holds nothing of the file's state
- A carried note names its earlier path in renderNote

## Directory

- [`ts/notes/`](../notes.md)

## Imports

- [`ts/notes/types.ts`](types.ts.md)

## Imported by

- [`ts/index.ts`](../index.ts.md)
- [`ts/module-map/render.ts`](../module-map/render.ts.md)
- [`ts/pages/render.ts`](../pages/render.ts.md)
- [`ts/render/pages.ts`](../render/pages.ts.md)
- [`ts/views/render.ts`](../views/render.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`stateMarker`](#interface-stateMarker) | function | ×3 | ×3 | The marker of a state: `?` unexplored, `!` stale, `~` check, empty for current. | `ts/notes/render.ts:33-35` |
| [`noteLines`](#interface-noteLines) | function | ×2 | ×2 | The note's text alone as lines: summary, entry, description, each non-empty list under its heading. | `ts/notes/render.ts:38-48` |
| [`renderNote`](#interface-renderNote) | function | ×2 | ×1 | One file read whole as markdown: path, state with reason, content hash, note, imports and importers. | `ts/notes/render.ts:88-96` |

<a id="interface-stateMarker"></a>

**`stateMarker`** · `ts/notes/render.ts:33-35` · function · ×3 files · ×3 uses

```ts
export function stateMarker(status: FileStatus): string
```

The marker of a state: `?` unexplored, `!` stale, `~` check, empty for current.

<a id="interface-noteLines"></a>

**`noteLines`** · `ts/notes/render.ts:38-48` · function · ×2 files · ×2 uses

```ts
export function noteLines(note: FileNote): string[]
```

The note's text alone as lines: summary, entry, description, each non-empty list under its heading.

<a id="interface-renderNote"></a>

**`renderNote`** · `ts/notes/render.ts:88-96` · function · ×2 files · ×1 uses

```ts
export function renderNote(read: NoteRead): string
```

One file read whole as markdown: path, state with reason, content hash, note, imports and importers.
