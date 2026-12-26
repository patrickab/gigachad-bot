# `genai-host/src/zettelkasten/store.ts`

Reads, searches and changes the user's zettelkasten, Markdown notes in one level of folders.

Consumes:
- The folder `ZK_ROOT`, by default `~/zettelkasten`

Provides:
- List, search, read, save, edit, move, mark read and delete notes, and manage folders, for the agent tools and the app's routes

Invariants:
- A note's name is unique across folders
- An edit replaces a file only while it still has the content the caller read

Facts:
- Nothing is cached or indexed: listing, searching and reading one note read the folders, and list and search read and parse every note
- Search terms are regular expressions that must all match; it yields to the event loop between notes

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
| [`listNotes`](#interface-listNotes) | function | ×3 | ×4 | Every note, the last changed first. | `genai-host/src/zettelkasten/store.ts:69-71` |
| [`NoteText`](#interface-NoteText) | type | ×2 | ×3 |  | `genai-host/src/zettelkasten/store.ts:57` |
| [`canBeFolder`](#interface-canBeFolder) | function | ×2 | ×2 | Whether a note can go into `name`: a folder there is, or a name a new one can get. | `genai-host/src/zettelkasten/store.ts:80-83` |
| [`listFolders`](#interface-listFolders) | function | ×2 | ×2 | Every folder by name, the empty ones too. | `genai-host/src/zettelkasten/store.ts:74-77` |
| [`searchNotes`](#interface-searchNotes) | function | ×2 | ×2 | The notes that match every term of `query`; terms are separated by spaces, matches in path, tags or title come first. | `genai-host/src/zettelkasten/store.ts:104-116` |
| [`NoteEntry`](#interface-NoteEntry) | type | ×1 | ×2 |  | `genai-host/src/zettelkasten/store.ts:40-54` |
| [`ZettelkastenError`](#interface-ZettelkastenError) | class | ×1 | ×2 |  | `genai-host/src/zettelkasten/store.ts:59-63` |
| [`createFolder`](#interface-createFolder) | function | ×1 | ×1 |  | `genai-host/src/zettelkasten/store.ts:189-194` |
| [`deleteFolder`](#interface-deleteFolder) | function | ×1 | ×1 | Delete an empty folder; one that holds anything, a file gigachad does not show included, is a `conflict`. | `genai-host/src/zettelkasten/store.ts:207-215` |
| [`deleteNote`](#interface-deleteNote) | function | ×1 | ×1 |  | `genai-host/src/zettelkasten/store.ts:172-176` |
| [`editNote`](#interface-editNote) | function | ×1 | ×1 | Replace the whole file of a note, header included, with what the user wrote; `replaced` is its `source` as they read it. | `genai-host/src/zettelkasten/store.ts:146-153` |
| [`markRead`](#interface-markRead) | function | ×1 | ×1 | Note that the user opened the note, which does not count as a change of it. | `genai-host/src/zettelkasten/store.ts:156-170` |
| [`moveNote`](#interface-moveNote) | function | ×1 | ×1 | Put the note into `folder`, created when missing; "" makes it unsorted. | `genai-host/src/zettelkasten/store.ts:179-187` |
| [`readNote`](#interface-readNote) | function | ×1 | ×1 |  | `genai-host/src/zettelkasten/store.ts:128-132` |
| [`renameFolder`](#interface-renameFolder) | function | ×1 | ×1 |  | `genai-host/src/zettelkasten/store.ts:196-204` |
| [`saveNote`](#interface-saveNote) | function | ×1 | ×1 | Store a new note as unread and return its name, made from its title; a taken name gets a number. Its folder is created… | `genai-host/src/zettelkasten/store.ts:135-143` |
| [`tagsIn`](#interface-tagsIn) | function | ×1 | ×1 | The tags in a header entry or an answer: a list or a text separated by commas, with or without `#`; what cannot be a… | `genai-host/src/zettelkasten/store.ts:91-95` |
| [`zettelkastenDir`](#interface-zettelkastenDir) | constant | ×1 | ×1 | "ZK" is short for zettelkasten, German for a box of linked notes. | `genai-host/src/zettelkasten/store.ts:66` |
| [`Note`](#interface-Note) | type | ×0 | ×0 | `source` is the whole file as it is on disk, header included. | `genai-host/src/zettelkasten/store.ts:56` |

<a id="interface-listNotes"></a>

**`listNotes`** · `genai-host/src/zettelkasten/store.ts:69-71` · function · ×3 files · ×4 uses

```ts
export async function listNotes(): Promise<NoteEntry[]>
```

Every note, the last changed first.

<a id="interface-NoteText"></a>

**`NoteText`** · `genai-host/src/zettelkasten/store.ts:57` · type · ×2 files · ×3 uses

```ts
export type NoteText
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

<a id="interface-searchNotes"></a>

**`searchNotes`** · `genai-host/src/zettelkasten/store.ts:104-116` · function · ×2 files · ×2 uses

```ts
export async function searchNotes(query: string): Promise<NoteEntry[]>
```

The notes that match every term of `query`; terms are separated by spaces, matches in path, tags or title come first.

- A term is a regular expression, whatever the case, so `|` is an "or" within it. One that is no valid expression is taken literally
- It is matched against `/folder/name #tag #tag`, title, summary and text as one, so `/databases` finds a folder and
  `#raft` a tag without a syntax of their own; a text that holds the same characters matches too

<a id="interface-NoteEntry"></a>

**`NoteEntry`** · `genai-host/src/zettelkasten/store.ts:40-54` · type · ×1 files · ×2 uses

```ts
export type NoteEntry
```

<a id="interface-ZettelkastenError"></a>

**`ZettelkastenError`** · `genai-host/src/zettelkasten/store.ts:59-63` · class · ×1 files · ×2 uses

```ts
export class ZettelkastenError extends Error
```

<a id="interface-createFolder"></a>

**`createFolder`** · `genai-host/src/zettelkasten/store.ts:189-194` · function · ×1 files · ×1 uses

```ts
export function createFolder(name: string): Promise<void>
```

<a id="interface-deleteFolder"></a>

**`deleteFolder`** · `genai-host/src/zettelkasten/store.ts:207-215` · function · ×1 files · ×1 uses

```ts
export function deleteFolder(name: string): Promise<void>
```

Delete an empty folder; one that holds anything, a file gigachad does not show included, is a `conflict`.

<a id="interface-deleteNote"></a>

**`deleteNote`** · `genai-host/src/zettelkasten/store.ts:172-176` · function · ×1 files · ×1 uses

```ts
export function deleteNote(name: string): Promise<void>
```

<a id="interface-editNote"></a>

**`editNote`** · `genai-host/src/zettelkasten/store.ts:146-153` · function · ×1 files · ×1 uses

```ts
export function editNote(name: string, source: string, replaced: string): Promise<void>
```

Replace the whole file of a note, header included, with what the user wrote; `replaced` is its `source` as they read it.

<a id="interface-markRead"></a>

**`markRead`** · `genai-host/src/zettelkasten/store.ts:156-170` · function · ×1 files · ×1 uses

```ts
export function markRead(name: string): Promise<void>
```

Note that the user opened the note, which does not count as a change of it.

<a id="interface-moveNote"></a>

**`moveNote`** · `genai-host/src/zettelkasten/store.ts:179-187` · function · ×1 files · ×1 uses

```ts
export function moveNote(name: string, folder: string): Promise<void>
```

Put the note into `folder`, created when missing; "" makes it unsorted.

<a id="interface-readNote"></a>

**`readNote`** · `genai-host/src/zettelkasten/store.ts:128-132` · function · ×1 files · ×1 uses

```ts
export async function readNote(name: string): Promise<Note>
```

<a id="interface-renameFolder"></a>

**`renameFolder`** · `genai-host/src/zettelkasten/store.ts:196-204` · function · ×1 files · ×1 uses

```ts
export function renameFolder(name: string, to: string): Promise<void>
```

<a id="interface-saveNote"></a>

**`saveNote`** · `genai-host/src/zettelkasten/store.ts:135-143` · function · ×1 files · ×1 uses

```ts
export function saveNote(text: NoteText, { folder = "", tags = [] }: { folder?: string; tags?: string[] } = {}): Promise<string>
```

Store a new note as unread and return its name, made from its title; a taken name gets a number. Its folder is created when it is missing.

<a id="interface-tagsIn"></a>

**`tagsIn`** · `genai-host/src/zettelkasten/store.ts:91-95` · function · ×1 files · ×1 uses

```ts
export function tagsIn(value: unknown): string[]
```

The tags in a header entry or an answer: a list or a text separated by commas, with or without `#`; what cannot be a tag is left out.

<a id="interface-zettelkastenDir"></a>

**`zettelkastenDir`** · `genai-host/src/zettelkasten/store.ts:66` · constant · ×1 files · ×1 uses

```ts
export const zettelkastenDir
```

"ZK" is short for zettelkasten, German for a box of linked notes.

<a id="interface-Note"></a>

**`Note`** · `genai-host/src/zettelkasten/store.ts:56` · type · ×0 files · ×0 uses

```ts
export type Note
```

`source` is the whole file as it is on disk, header included.
