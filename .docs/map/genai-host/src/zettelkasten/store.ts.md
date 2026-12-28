# `genai-host/src/zettelkasten/store.ts`

Reads, searches and changes the user's zettelkasten, Markdown notes in one level of folders.

Consumes:
- The zettelkasten folder
- matchNotes.ts, run as a process of its own for search

Provides:
- List, search, read, save, edit, move, mark read and delete notes, store images and manage folders, for the agent tools and the app's routes

Invariants:
- A note's name is unique across folders and changes with neither title nor folder, so links survive both
- Images lie in `imgs`, which is no folder of notes, and are named from the root, so moving a note breaks nothing
- Folder names are found whatever their case
- Header entries gigachad does not know must be kept, as Obsidian and the user write them
- Changes run one after another only within one process
- An edit replaces a file only while it still has the content the caller read
- The rule that tells code from note links must match src/frontend/features/zettelkasten/noteLinks.ts; a changed rule needs a case in genai-host/test/noteLinkCases.json, which both sides' tests read

Facts:
- Nothing is cached or indexed: listing and searching read and parse every note
- Search terms are regular expressions that must all match; a search over 2 seconds is refused as `invalid`

## Directory

- [`genai-host/src/zettelkasten/`](../zettelkasten.md)

## Imports

- [`genai-host/src/answer-schemas.ts`](../answer-schemas.ts.md)
- [`genai-host/src/json.ts`](../json.ts.md)
- [`genai-host/src/zettelkasten/matchNotes.ts`](matchNotes.ts.md)
- [`genai-host/src/zettelkasten/noteFile.ts`](noteFile.ts.md)

## Imported by

- [`genai-host/src/tools/zettelkasten.ts`](../tools/zettelkasten.ts.md)
- [`genai-host/src/zettelkasten/routes.ts`](routes.ts.md)
- [`genai-host/src/zettelkasten/sortNote.ts`](sortNote.ts.md)
- [`genai-host/src/zettelkasten/writeRequest.ts`](writeRequest.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`listNotes`](#interface-listNotes) | function | ×3 | ×4 | The last changed first. | `genai-host/src/zettelkasten/store.ts:38-40` |
| [`NoteText`](#interface-NoteText) | type | ×2 | ×3 |  | `genai-host/src/zettelkasten/store.ts:29` |
| [`canBeFolder`](#interface-canBeFolder) | function | ×2 | ×2 | Whether `name` is a folder or can become one. | `genai-host/src/zettelkasten/store.ts:49-52` |
| [`listFolders`](#interface-listFolders) | function | ×2 | ×2 | Sorted by name, the empty ones too. | `genai-host/src/zettelkasten/store.ts:43-46` |
| [`searchNotes`](#interface-searchNotes) | function | ×2 | ×2 | The notes that match every term of `query`; terms are separated by spaces, matches in path, tags or title come first. | `genai-host/src/zettelkasten/store.ts:73-81` |
| [`NoteEntry`](#interface-NoteEntry) | type | ×1 | ×2 |  | `genai-host/src/zettelkasten/store.ts:27` |
| [`ZettelkastenError`](#interface-ZettelkastenError) | class | ×1 | ×2 |  | `genai-host/src/zettelkasten/store.ts:31-35` |
| [`createFolder`](#interface-createFolder) | function | ×1 | ×1 |  | `genai-host/src/zettelkasten/store.ts:160-165` |
| [`deleteFolder`](#interface-deleteFolder) | function | ×1 | ×1 | Refuses a folder that holds anything, a file the app does not show included. | `genai-host/src/zettelkasten/store.ts:178-186` |
| [`deleteNote`](#interface-deleteNote) | function | ×1 | ×1 |  | `genai-host/src/zettelkasten/store.ts:143-147` |
| [`editNote`](#interface-editNote) | function | ×1 | ×1 | Replace a note's whole file, header included; a `conflict` unless `replaced` is still its `source`. | `genai-host/src/zettelkasten/store.ts:118-125` |
| [`markRead`](#interface-markRead) | function | ×1 | ×1 | Mark the note as read by the user, which leaves its date of change. | `genai-host/src/zettelkasten/store.ts:128-141` |
| [`moveNote`](#interface-moveNote) | function | ×1 | ×1 | The folder is created when it is missing; "" makes the note unsorted. | `genai-host/src/zettelkasten/store.ts:150-158` |
| [`readImage`](#interface-readImage) | function | ×1 | ×1 | `data` is base64. | `genai-host/src/zettelkasten/store.ts:200-206` |
| [`readNote`](#interface-readNote) | function | ×1 | ×1 |  | `genai-host/src/zettelkasten/store.ts:100-104` |
| [`renameFolder`](#interface-renameFolder) | function | ×1 | ×1 |  | `genai-host/src/zettelkasten/store.ts:167-175` |
| [`saveImage`](#interface-saveImage) | function | ×1 | ×1 | Store a PNG (base64); `reference` is the Markdown that shows it in any note. | `genai-host/src/zettelkasten/store.ts:189-197` |
| [`saveNote`](#interface-saveNote) | function | ×1 | ×1 | Store a new note as unread and return its name, made from its title. Its folder is created when it is missing. | `genai-host/src/zettelkasten/store.ts:107-115` |
| [`tagsIn`](#interface-tagsIn) | function | ×1 | ×1 | The tags in a list or a text separated by commas, with or without `#`; what cannot be a tag is left out. | `genai-host/src/zettelkasten/store.ts:60-64` |
| [`Note`](#interface-Note) | type | ×0 | ×0 |  | `genai-host/src/zettelkasten/store.ts:28` |

<a id="interface-listNotes"></a>

**`listNotes`** · `genai-host/src/zettelkasten/store.ts:38-40` · function · ×3 files · ×4 uses

```ts
export async function listNotes(): Promise<NoteEntry[]>
```

The last changed first.

<a id="interface-NoteText"></a>

**`NoteText`** · `genai-host/src/zettelkasten/store.ts:29` · type · ×2 files · ×3 uses

```ts
export type NoteText
```

<a id="interface-canBeFolder"></a>

**`canBeFolder`** · `genai-host/src/zettelkasten/store.ts:49-52` · function · ×2 files · ×2 uses

```ts
export async function canBeFolder(name: string): Promise<boolean>
```

Whether `name` is a folder or can become one.

<a id="interface-listFolders"></a>

**`listFolders`** · `genai-host/src/zettelkasten/store.ts:43-46` · function · ×2 files · ×2 uses

```ts
export async function listFolders(): Promise<string[]>
```

Sorted by name, the empty ones too.

<a id="interface-searchNotes"></a>

**`searchNotes`** · `genai-host/src/zettelkasten/store.ts:73-81` · function · ×2 files · ×2 uses

```ts
export async function searchNotes(query: string): Promise<NoteEntry[]>
```

The notes that match every term of `query`; terms are separated by spaces, matches in path, tags or title come first.

- A term is a regular expression, whatever the case, so `|` is an "or" within it. One that is no valid expression is taken literally
- It is matched against `/folder/name #tag #tag`, title, summary and text as one, so `/databases` finds a folder and `#raft` a tag
- A search that takes too long is refused as `invalid`

<a id="interface-NoteEntry"></a>

**`NoteEntry`** · `genai-host/src/zettelkasten/store.ts:27` · type · ×1 files · ×2 uses

```ts
export type NoteEntry
```

<a id="interface-ZettelkastenError"></a>

**`ZettelkastenError`** · `genai-host/src/zettelkasten/store.ts:31-35` · class · ×1 files · ×2 uses

```ts
export class ZettelkastenError extends Error
```

<a id="interface-createFolder"></a>

**`createFolder`** · `genai-host/src/zettelkasten/store.ts:160-165` · function · ×1 files · ×1 uses

```ts
export function createFolder(name: string): Promise<void>
```

<a id="interface-deleteFolder"></a>

**`deleteFolder`** · `genai-host/src/zettelkasten/store.ts:178-186` · function · ×1 files · ×1 uses

```ts
export function deleteFolder(name: string): Promise<void>
```

Refuses a folder that holds anything, a file the app does not show included.

<a id="interface-deleteNote"></a>

**`deleteNote`** · `genai-host/src/zettelkasten/store.ts:143-147` · function · ×1 files · ×1 uses

```ts
export function deleteNote(name: string): Promise<void>
```

<a id="interface-editNote"></a>

**`editNote`** · `genai-host/src/zettelkasten/store.ts:118-125` · function · ×1 files · ×1 uses

```ts
export function editNote(name: string, source: string, replaced: string): Promise<void>
```

Replace a note's whole file, header included; a `conflict` unless `replaced` is still its `source`.

<a id="interface-markRead"></a>

**`markRead`** · `genai-host/src/zettelkasten/store.ts:128-141` · function · ×1 files · ×1 uses

```ts
export function markRead(name: string): Promise<void>
```

Mark the note as read by the user, which leaves its date of change.

<a id="interface-moveNote"></a>

**`moveNote`** · `genai-host/src/zettelkasten/store.ts:150-158` · function · ×1 files · ×1 uses

```ts
export function moveNote(name: string, folder: string): Promise<void>
```

The folder is created when it is missing; "" makes the note unsorted.

<a id="interface-readImage"></a>

**`readImage`** · `genai-host/src/zettelkasten/store.ts:200-206` · function · ×1 files · ×1 uses

```ts
export async function readImage(name: string): Promise<Answer<"ZettelkastenImageData">>
```

`data` is base64.

<a id="interface-readNote"></a>

**`readNote`** · `genai-host/src/zettelkasten/store.ts:100-104` · function · ×1 files · ×1 uses

```ts
export async function readNote(name: string): Promise<Note>
```

<a id="interface-renameFolder"></a>

**`renameFolder`** · `genai-host/src/zettelkasten/store.ts:167-175` · function · ×1 files · ×1 uses

```ts
export function renameFolder(name: string, to: string): Promise<void>
```

<a id="interface-saveImage"></a>

**`saveImage`** · `genai-host/src/zettelkasten/store.ts:189-197` · function · ×1 files · ×1 uses

```ts
export async function saveImage(name: string, data: string): Promise<Answer<"ZettelkastenImage">>
```

Store a PNG (base64); `reference` is the Markdown that shows it in any note.

<a id="interface-saveNote"></a>

**`saveNote`** · `genai-host/src/zettelkasten/store.ts:107-115` · function · ×1 files · ×1 uses

```ts
export function saveNote(text: NoteText, { folder = "", tags = [] }: { folder?: string; tags?: string[] } = {}): Promise<string>
```

Store a new note as unread and return its name, made from its title. Its folder is created when it is missing.

<a id="interface-tagsIn"></a>

**`tagsIn`** · `genai-host/src/zettelkasten/store.ts:60-64` · function · ×1 files · ×1 uses

```ts
export function tagsIn(value: unknown): string[]
```

The tags in a list or a text separated by commas, with or without `#`; what cannot be a tag is left out.

<a id="interface-Note"></a>

**`Note`** · `genai-host/src/zettelkasten/store.ts:28` · type · ×0 files · ×0 uses

```ts
export type Note
```
