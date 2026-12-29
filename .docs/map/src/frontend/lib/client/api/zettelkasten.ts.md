# `src/frontend/lib/client/api/zettelkasten.ts`

Backend calls to search, read, edit, move and delete the user's linked notes (zettelkasten) and their folders.

Consumes:
- Backend routes under `/api/pi/zettelkasten`, their answers unwrapped by `relayedDataOf`

Provides:
- Search for notes holding every word of a query, the last changed first; an empty query lists all
- Reading, marking as read, editing, moving and deleting one note, and creating, renaming and deleting folders
- A saved plot stored as a still image, answered as the Markdown that shows it in a note

Facts:
- A note's `name` identifies it and is what `[[name]]` links to
- An edit replaces the whole file, header included, and is refused when the file no longer equals the source it was read with
- The folder `""` means unsorted
- Only an empty folder can be deleted

## Directory

- [`src/frontend/lib/client/api/`](../api.md)

## Imports

- [`src/frontend/lib/client/http/request.ts`](../http/request.ts.md)

## Imported by

- [`src/frontend/lib/client/api/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ZettelkastenEntry`](#interface-ZettelkastenEntry) | type | ×5 | ×11 | A note as the list shows it; `name` identifies it and is what `[[name]]` links to. | `src/frontend/lib/client/api/zettelkasten.ts:6` |
| [`markZettelkastenNoteRead`](#interface-markZettelkastenNoteRead) | function | ×2 | ×2 |  | `src/frontend/lib/client/api/zettelkasten.ts:19-21` |
| [`zettelkastenNote`](#interface-zettelkastenNote) | function | ×2 | ×3 |  | `src/frontend/lib/client/api/zettelkasten.ts:15-17` |
| [`ZettelkastenNote`](#interface-ZettelkastenNote) | type | ×1 | ×1 | A note with its Markdown text. | `src/frontend/lib/client/api/zettelkasten.ts:8` |
| [`createZettelkastenFolder`](#interface-createZettelkastenFolder) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/zettelkasten.ts:47-49` |
| [`deleteZettelkastenFolder`](#interface-deleteZettelkastenFolder) | function | ×1 | ×1 | Delete an empty folder; one that holds anything is refused. | `src/frontend/lib/client/api/zettelkasten.ts:56-58` |
| [`deleteZettelkastenNote`](#interface-deleteZettelkastenNote) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/zettelkasten.ts:23-25` |
| [`editZettelkastenNote`](#interface-editZettelkastenNote) | function | ×1 | ×1 | Replace a note's whole file, header included; refused when it no longer is `replaced`, the `source` it was read with. | `src/frontend/lib/client/api/zettelkasten.ts:28-30` |
| [`moveZettelkastenNote`](#interface-moveZettelkastenNote) | function | ×1 | ×1 | Move a note into `folder`, "" for unsorted. | `src/frontend/lib/client/api/zettelkasten.ts:38-40` |
| [`renameZettelkastenFolder`](#interface-renameZettelkastenFolder) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/zettelkasten.ts:51-53` |
| [`storeZettelkastenPlot`](#interface-storeZettelkastenPlot) | function | ×1 | ×1 | Store the saved plot *plot* as a still image for the notes, resolving to the Markdown that shows it in any of them. | `src/frontend/lib/client/api/zettelkasten.ts:33-35` |
| [`zettelkastenFolders`](#interface-zettelkastenFolders) | function | ×1 | ×1 | The names of all folders, the empty ones too. | `src/frontend/lib/client/api/zettelkasten.ts:43-45` |
| [`zettelkastenNotes`](#interface-zettelkastenNotes) | function | ×1 | ×2 | The notes that hold every word of `query`, the last changed first; all of them for an empty one. | `src/frontend/lib/client/api/zettelkasten.ts:11-13` |

<a id="interface-ZettelkastenEntry"></a>

**`ZettelkastenEntry`** · `src/frontend/lib/client/api/zettelkasten.ts:6` · type · ×5 files · ×11 uses

```ts
export type ZettelkastenEntry
```

A note as the list shows it; `name` identifies it and is what `[[name]]` links to.

<a id="interface-markZettelkastenNoteRead"></a>

**`markZettelkastenNoteRead`** · `src/frontend/lib/client/api/zettelkasten.ts:19-21` · function · ×2 files · ×2 uses

```ts
export async function markZettelkastenNoteRead(name: string): Promise<void>
```

<a id="interface-zettelkastenNote"></a>

**`zettelkastenNote`** · `src/frontend/lib/client/api/zettelkasten.ts:15-17` · function · ×2 files · ×3 uses

```ts
export async function zettelkastenNote(name: string, signal?: AbortSignal): Promise<ZettelkastenNote>
```

<a id="interface-ZettelkastenNote"></a>

**`ZettelkastenNote`** · `src/frontend/lib/client/api/zettelkasten.ts:8` · type · ×1 files · ×1 uses

```ts
export type ZettelkastenNote
```

A note with its Markdown text.

<a id="interface-createZettelkastenFolder"></a>

**`createZettelkastenFolder`** · `src/frontend/lib/client/api/zettelkasten.ts:47-49` · function · ×1 files · ×1 uses

```ts
export async function createZettelkastenFolder(folder: string): Promise<void>
```

<a id="interface-deleteZettelkastenFolder"></a>

**`deleteZettelkastenFolder`** · `src/frontend/lib/client/api/zettelkasten.ts:56-58` · function · ×1 files · ×1 uses

```ts
export async function deleteZettelkastenFolder(folder: string): Promise<void>
```

Delete an empty folder; one that holds anything is refused.

<a id="interface-deleteZettelkastenNote"></a>

**`deleteZettelkastenNote`** · `src/frontend/lib/client/api/zettelkasten.ts:23-25` · function · ×1 files · ×1 uses

```ts
export async function deleteZettelkastenNote(name: string): Promise<void>
```

<a id="interface-editZettelkastenNote"></a>

**`editZettelkastenNote`** · `src/frontend/lib/client/api/zettelkasten.ts:28-30` · function · ×1 files · ×1 uses

```ts
export async function editZettelkastenNote(name: string, source: string, replaced: string): Promise<void>
```

Replace a note's whole file, header included; refused when it no longer is `replaced`, the `source` it was read with.

<a id="interface-moveZettelkastenNote"></a>

**`moveZettelkastenNote`** · `src/frontend/lib/client/api/zettelkasten.ts:38-40` · function · ×1 files · ×1 uses

```ts
export async function moveZettelkastenNote(name: string, folder: string): Promise<void>
```

Move a note into `folder`, "" for unsorted.

<a id="interface-renameZettelkastenFolder"></a>

**`renameZettelkastenFolder`** · `src/frontend/lib/client/api/zettelkasten.ts:51-53` · function · ×1 files · ×1 uses

```ts
export async function renameZettelkastenFolder(folder: string, to: string): Promise<void>
```

<a id="interface-storeZettelkastenPlot"></a>

**`storeZettelkastenPlot`** · `src/frontend/lib/client/api/zettelkasten.ts:33-35` · function · ×1 files · ×1 uses

```ts
export async function storeZettelkastenPlot(plot: string): Promise<string>
```

Store the saved plot *plot* as a still image for the notes, resolving to the Markdown that shows it in any of them.

<a id="interface-zettelkastenFolders"></a>

**`zettelkastenFolders`** · `src/frontend/lib/client/api/zettelkasten.ts:43-45` · function · ×1 files · ×1 uses

```ts
export async function zettelkastenFolders(signal?: AbortSignal): Promise<string[]>
```

The names of all folders, the empty ones too.

<a id="interface-zettelkastenNotes"></a>

**`zettelkastenNotes`** · `src/frontend/lib/client/api/zettelkasten.ts:11-13` · function · ×1 files · ×2 uses

```ts
export async function zettelkastenNotes(query: string, signal?: AbortSignal): Promise<ZettelkastenEntry[]>
```

The notes that hold every word of `query`, the last changed first; all of them for an empty one.
