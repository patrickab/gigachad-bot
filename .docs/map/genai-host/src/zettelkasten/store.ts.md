# `genai-host/src/zettelkasten/store.ts`

The user's zettelkasten: Markdown notes sorted into folders, written by agents and read by the user in the app.

## Directory

- [`genai-host/src/zettelkasten/`](../zettelkasten.md)

## Imports

- [`genai-host/src/json.ts`](../json.ts.md)

## Imported by

- [`genai-host/src/tools/zettelkasten.ts`](../tools/zettelkasten.ts.md)
- [`genai-host/src/zettelkasten/routes.ts`](routes.ts.md)
- [`genai-host/src/zettelkasten/sortNote.ts`](sortNote.ts.md)
- [`genai-host/src/zettelkasten/writeRequest.ts`](writeRequest.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`NoteEntry`](#interface-NoteEntry) | type | ×3 | ×4 |  | `genai-host/src/zettelkasten/store.ts:41-55` |
| [`listNotes`](#interface-listNotes) | function | ×3 | ×4 | Every note, the last changed first. | `genai-host/src/zettelkasten/store.ts:69-71` |
| [`Note`](#interface-Note) | type | ×2 | ×3 | `source` is the whole file as it is on disk, header included. | `genai-host/src/zettelkasten/store.ts:57` |
| [`NoteText`](#interface-NoteText) | type | ×2 | ×3 |  | `genai-host/src/zettelkasten/store.ts:58` |
| [`ZettelkastenError`](#interface-ZettelkastenError) | class | ×2 | ×3 |  | `genai-host/src/zettelkasten/store.ts:60-64` |
| [`canBeFolder`](#interface-canBeFolder) | function | ×2 | ×2 | Whether a note can go into `name`: a folder there is, or a name a new one can get. | `genai-host/src/zettelkasten/store.ts:80-83` |
| [`listFolders`](#interface-listFolders) | function | ×2 | ×2 | Every folder by name, the empty ones too. | `genai-host/src/zettelkasten/store.ts:74-77` |
| [`moveNote`](#interface-moveNote) | function | ×2 | ×2 | Put the note into `folder`, created when missing; "" makes it unsorted. | `genai-host/src/zettelkasten/store.ts:177-185` |
| [`readNote`](#interface-readNote) | function | ×2 | ×2 |  | `genai-host/src/zettelkasten/store.ts:112-116` |
| [`searchNotes`](#interface-searchNotes) | function | ×2 | ×2 | The notes that hold every word of `query` in name, title, summary, tags or text, `#word` only as a tag; matches in name… | `genai-host/src/zettelkasten/store.ts:98-108` |
| [`createFolder`](#interface-createFolder) | function | ×1 | ×1 |  | `genai-host/src/zettelkasten/store.ts:187-192` |
| [`deleteFolder`](#interface-deleteFolder) | function | ×1 | ×1 | Delete an empty folder; one that holds anything, a file gigachad does not show included, is a `conflict`. | `genai-host/src/zettelkasten/store.ts:205-213` |
| [`deleteNote`](#interface-deleteNote) | function | ×1 | ×1 |  | `genai-host/src/zettelkasten/store.ts:170-174` |
| [`editNote`](#interface-editNote) | function | ×1 | ×1 | Replace the whole file of a note, header included, with what the user wrote; `replaced` is its `source` as they read it. | `genai-host/src/zettelkasten/store.ts:144-151` |
| [`markRead`](#interface-markRead) | function | ×1 | ×1 | Note that the user opened the note, which does not count as a change of it. | `genai-host/src/zettelkasten/store.ts:154-168` |
| [`renameFolder`](#interface-renameFolder) | function | ×1 | ×1 |  | `genai-host/src/zettelkasten/store.ts:194-202` |
| [`saveNote`](#interface-saveNote) | function | ×1 | ×1 | Store a note as unread and return its name. | `genai-host/src/zettelkasten/store.ts:125-141` |
| [`tagsIn`](#interface-tagsIn) | function | ×1 | ×1 | The tags in a header entry or an answer: a list or a text separated by commas, with or without `#`; what cannot be a… | `genai-host/src/zettelkasten/store.ts:91-95` |
| [`zettelkastenDir`](#interface-zettelkastenDir) | constant | ×0 | ×0 |  | `genai-host/src/zettelkasten/store.ts:66` |

<a id="interface-NoteEntry"></a>

**`NoteEntry`** · `genai-host/src/zettelkasten/store.ts:41-55` · type · ×3 files · ×4 uses

```ts
export type NoteEntry
```

<a id="interface-listNotes"></a>

**`listNotes`** · `genai-host/src/zettelkasten/store.ts:69-71` · function · ×3 files · ×4 uses

```ts
export async function listNotes(): Promise<NoteEntry[]>
```

Every note, the last changed first.

<a id="interface-Note"></a>

**`Note`** · `genai-host/src/zettelkasten/store.ts:57` · type · ×2 files · ×3 uses

```ts
export type Note
```

`source` is the whole file as it is on disk, header included.

<a id="interface-NoteText"></a>

**`NoteText`** · `genai-host/src/zettelkasten/store.ts:58` · type · ×2 files · ×3 uses

```ts
export type NoteText
```

<a id="interface-ZettelkastenError"></a>

**`ZettelkastenError`** · `genai-host/src/zettelkasten/store.ts:60-64` · class · ×2 files · ×3 uses

```ts
export class ZettelkastenError extends Error
```

<a id="interface-canBeFolder"></a>

**`canBeFolder`** · `genai-host/src/zettelkasten/store.ts:80-83` · function · ×2 files · ×2 uses

```ts
export async function canBeFolder(name: string): Promise<boolean>
```

Whether a note can go into `name`: a folder there is, or a name a new one can get.

<a id="interface-listFolders"></a>

**`listFolders`** · `genai-host/src/zettelkasten/store.ts:74-77` · function · ×2 files · ×2 uses

```ts
export async function listFolders(): Promise<string[]>
```

Every folder by name, the empty ones too.

<a id="interface-moveNote"></a>

**`moveNote`** · `genai-host/src/zettelkasten/store.ts:177-185` · function · ×2 files · ×2 uses

```ts
export function moveNote(name: string, folder: string): Promise<void>
```

Put the note into `folder`, created when missing; "" makes it unsorted.

<a id="interface-readNote"></a>

**`readNote`** · `genai-host/src/zettelkasten/store.ts:112-116` · function · ×2 files · ×2 uses

```ts
export async function readNote(name: string): Promise<Note>
```

<a id="interface-searchNotes"></a>

**`searchNotes`** · `genai-host/src/zettelkasten/store.ts:98-108` · function · ×2 files · ×2 uses

```ts
export async function searchNotes(query: string): Promise<NoteEntry[]>
```

The notes that hold every word of `query` in name, title, summary, tags or text, `#word` only as a tag; matches in name or title come first.

<a id="interface-createFolder"></a>

**`createFolder`** · `genai-host/src/zettelkasten/store.ts:187-192` · function · ×1 files · ×1 uses

```ts
export function createFolder(name: string): Promise<void>
```

<a id="interface-deleteFolder"></a>

**`deleteFolder`** · `genai-host/src/zettelkasten/store.ts:205-213` · function · ×1 files · ×1 uses

```ts
export function deleteFolder(name: string): Promise<void>
```

Delete an empty folder; one that holds anything, a file gigachad does not show included, is a `conflict`.

<a id="interface-deleteNote"></a>

**`deleteNote`** · `genai-host/src/zettelkasten/store.ts:170-174` · function · ×1 files · ×1 uses

```ts
export function deleteNote(name: string): Promise<void>
```

<a id="interface-editNote"></a>

**`editNote`** · `genai-host/src/zettelkasten/store.ts:144-151` · function · ×1 files · ×1 uses

```ts
export function editNote(name: string, source: string, replaced: string): Promise<void>
```

Replace the whole file of a note, header included, with what the user wrote; `replaced` is its `source` as they read it.

<a id="interface-markRead"></a>

**`markRead`** · `genai-host/src/zettelkasten/store.ts:154-168` · function · ×1 files · ×1 uses

```ts
export function markRead(name: string): Promise<void>
```

Note that the user opened the note, which does not count as a change of it.

<a id="interface-renameFolder"></a>

**`renameFolder`** · `genai-host/src/zettelkasten/store.ts:194-202` · function · ×1 files · ×1 uses

```ts
export function renameFolder(name: string, to: string): Promise<void>
```

<a id="interface-saveNote"></a>

**`saveNote`** · `genai-host/src/zettelkasten/store.ts:125-141` · function · ×1 files · ×1 uses

```ts
export function saveNote(text: NoteText, { folder = "", tags = [], replaced }: { folder?: string; tags?: string[]; replaced?: Note } = {}): Promise<string>
```

Store a note as unread and return its name.

- A new note is named after its title, a taken name gets a number; its folder is created when it is missing
- `replaced` is the note as the caller read it, which keeps its folder and tags: `conflict` when its title, summary or text
  changed since, `not_found` when it is gone

<a id="interface-tagsIn"></a>

**`tagsIn`** · `genai-host/src/zettelkasten/store.ts:91-95` · function · ×1 files · ×1 uses

```ts
export function tagsIn(value: unknown): string[]
```

The tags in a header entry or an answer: a list or a text separated by commas, with or without `#`; what cannot be a tag is left out.

<a id="interface-zettelkastenDir"></a>

**`zettelkastenDir`** · `genai-host/src/zettelkasten/store.ts:66` · constant · ×0 files · ×0 uses

```ts
export const zettelkastenDir
```
