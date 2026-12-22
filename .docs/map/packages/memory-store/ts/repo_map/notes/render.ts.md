# `packages/memory-store/ts/repo_map/notes/render.ts`

Renders file notes as compact markdown for agents (tool answers, contexts) and people (the CLI).

## Directory

- [`packages/memory-store/ts/repo_map/notes/`](../notes.md)

## Imports

- [`packages/memory-store/ts/repo_map/notes/types.ts`](types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/index.ts`](../index.ts.md)
- [`packages/memory-store/ts/repo_map/module-map/render.ts`](../module-map/render.ts.md)
- [`packages/memory-store/ts/repo_map/pages/render.ts`](../pages/render.ts.md)
- [`packages/memory-store/ts/repo_map/render/pages.ts`](../render/pages.ts.md)
- [`packages/memory-store/ts/repo_map/views/render.ts`](../views/render.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`stateMarker`](#interface-stateMarker) | function | ×3 | ×3 | The marker of a state: `?` unexplored, `!` stale, `~` check, empty for current. | `packages/memory-store/ts/repo_map/notes/render.ts:33-35` |
| [`noteLines`](#interface-noteLines) | function | ×2 | ×2 | The note's text alone as lines: summary, entry, description, each non-empty list under its heading. | `packages/memory-store/ts/repo_map/notes/render.ts:38-48` |
| [`renderNote`](#interface-renderNote) | function | ×2 | ×1 | One file read whole as markdown: path, state with reason, content hash, note, imports and importers. | `packages/memory-store/ts/repo_map/notes/render.ts:88-96` |

<a id="interface-stateMarker"></a>

**`stateMarker`** · `packages/memory-store/ts/repo_map/notes/render.ts:33-35` · function · ×3 files · ×3 uses

```ts
export function stateMarker(status: FileStatus): string
```

The marker of a state: `?` unexplored, `!` stale, `~` check, empty for current.

<a id="interface-noteLines"></a>

**`noteLines`** · `packages/memory-store/ts/repo_map/notes/render.ts:38-48` · function · ×2 files · ×2 uses

```ts
export function noteLines(note: FileNote): string[]
```

The note's text alone as lines: summary, entry, description, each non-empty list under its heading.

<a id="interface-renderNote"></a>

**`renderNote`** · `packages/memory-store/ts/repo_map/notes/render.ts:88-96` · function · ×2 files · ×1 uses

```ts
export function renderNote(read: NoteRead): string
```

One file read whole as markdown: path, state with reason, content hash, note, imports and importers.
