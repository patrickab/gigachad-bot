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
| [`listNotes`](#interface-listNotes) | function | ×3 | ×4 | The last changed first. | `genai-host/src/zettelkasten/store.ts:54-56` |
| [`NoteText`](#interface-NoteText) | type | ×2 | ×3 |  | `genai-host/src/zettelkasten/store.ts:45` |
| [`canBeFolder`](#interface-canBeFolder) | function | ×2 | ×2 | Whether `name` is a folder or can become one. | `genai-host/src/zettelkasten/store.ts:65-68` |
| [`listFolders`](#interface-listFolders) | function | ×2 | ×2 | Sorted by name, the empty ones too. | `genai-host/src/zettelkasten/store.ts:59-62` |
| [`searchNotes`](#interface-searchNotes) | function | ×2 | ×2 | The notes that match every term of `query`; terms are separated by spaces, matches in path, tags or title come first. | `genai-host/src/zettelkasten/store.ts:89-97` |
| [`NoteEntry`](#interface-NoteEntry) | type | ×1 | ×2 |  | `genai-host/src/zettelkasten/store.ts:26-42` |
| [`ZettelkastenError`](#interface-ZettelkastenError) | class | ×1 | ×2 |  | `genai-host/src/zettelkasten/store.ts:47-51` |
| [`createFolder`](#interface-createFolder) | function | ×1 | ×1 |  | `genai-host/src/zettelkasten/store.ts:176-181` |
| [`deleteFolder`](#interface-deleteFolder) | function | ×1 | ×1 | Refuses a folder that holds anything, a file the app does not show included. | `genai-host/src/zettelkasten/store.ts:194-202` |
| [`deleteNote`](#interface-deleteNote) | function | ×1 | ×1 |  | `genai-host/src/zettelkasten/store.ts:159-163` |
| [`editNote`](#interface-editNote) | function | ×1 | ×1 | Replace a note's whole file, header included; a `conflict` unless `replaced` is still its `source`. | `genai-host/src/zettelkasten/store.ts:134-141` |
| [`markRead`](#interface-markRead) | function | ×1 | ×1 | Mark the note as read by the user, which leaves its date of change. | `genai-host/src/zettelkasten/store.ts:144-157` |
| [`moveNote`](#interface-moveNote) | function | ×1 | ×1 | The folder is created when it is missing; "" makes the note unsorted. | `genai-host/src/zettelkasten/store.ts:166-174` |
| [`readImage`](#interface-readImage) | function | ×1 | ×1 | `data` is base64. | `genai-host/src/zettelkasten/store.ts:216-222` |
| [`readNote`](#interface-readNote) | function | ×1 | ×1 |  | `genai-host/src/zettelkasten/store.ts:116-120` |
| [`renameFolder`](#interface-renameFolder) | function | ×1 | ×1 |  | `genai-host/src/zettelkasten/store.ts:183-191` |
| [`saveImage`](#interface-saveImage) | function | ×1 | ×1 | Store a PNG (base64); `reference` is the Markdown that shows it in any note. | `genai-host/src/zettelkasten/store.ts:205-213` |
| [`saveNote`](#interface-saveNote) | function | ×1 | ×1 | Store a new note as unread and return its name, made from its title. Its folder is created when it is missing. | `genai-host/src/zettelkasten/store.ts:123-131` |
| [`tagsIn`](#interface-tagsIn) | function | ×1 | ×1 | The tags in a list or a text separated by commas, with or without `#`; what cannot be a tag is left out. | `genai-host/src/zettelkasten/store.ts:76-80` |
| [`Note`](#interface-Note) | type | ×0 | ×0 | `source` is the whole file as it is on disk, header included. | `genai-host/src/zettelkasten/store.ts:44` |

<a id="interface-listNotes"></a>

**`listNotes`** · `genai-host/src/zettelkasten/store.ts:54-56` · function · ×3 files · ×4 uses

```ts
export async function listNotes(): Promise<NoteEntry[]>
```

The last changed first.

<a id="interface-NoteText"></a>

**`NoteText`** · `genai-host/src/zettelkasten/store.ts:45` · type · ×2 files · ×3 uses

```ts
export type NoteText
```

<a id="interface-canBeFolder"></a>

**`canBeFolder`** · `genai-host/src/zettelkasten/store.ts:65-68` · function · ×2 files · ×2 uses

```ts
export async function canBeFolder(name: string): Promise<boolean>
```

Whether `name` is a folder or can become one.

<a id="interface-listFolders"></a>

**`listFolders`** · `genai-host/src/zettelkasten/store.ts:59-62` · function · ×2 files · ×2 uses

```ts
export async function listFolders(): Promise<string[]>
```

Sorted by name, the empty ones too.

<a id="interface-searchNotes"></a>

**`searchNotes`** · `genai-host/src/zettelkasten/store.ts:89-97` · function · ×2 files · ×2 uses

```ts
export async function searchNotes(query: string): Promise<NoteEntry[]>
```

The notes that match every term of `query`; terms are separated by spaces, matches in path, tags or title come first.

- A term is a regular expression, whatever the case, so `|` is an "or" within it. One that is no valid expression is taken literally
- It is matched against `/folder/name #tag #tag`, title, summary and text as one, so `/databases` finds a folder and `#raft` a tag
- A search that takes too long is refused as `invalid`

<a id="interface-NoteEntry"></a>

**`NoteEntry`** · `genai-host/src/zettelkasten/store.ts:26-42` · type · ×1 files · ×2 uses

```ts
export type NoteEntry
```

<a id="interface-ZettelkastenError"></a>

**`ZettelkastenError`** · `genai-host/src/zettelkasten/store.ts:47-51` · class · ×1 files · ×2 uses

```ts
export class ZettelkastenError extends Error
```

<a id="interface-createFolder"></a>

**`createFolder`** · `genai-host/src/zettelkasten/store.ts:176-181` · function · ×1 files · ×1 uses

```ts
export function createFolder(name: string): Promise<void>
```

<a id="interface-deleteFolder"></a>

**`deleteFolder`** · `genai-host/src/zettelkasten/store.ts:194-202` · function · ×1 files · ×1 uses

```ts
export function deleteFolder(name: string): Promise<void>
```

Refuses a folder that holds anything, a file the app does not show included.

<a id="interface-deleteNote"></a>

**`deleteNote`** · `genai-host/src/zettelkasten/store.ts:159-163` · function · ×1 files · ×1 uses

```ts
export function deleteNote(name: string): Promise<void>
```

<a id="interface-editNote"></a>

**`editNote`** · `genai-host/src/zettelkasten/store.ts:134-141` · function · ×1 files · ×1 uses

```ts
export function editNote(name: string, source: string, replaced: string): Promise<void>
```

Replace a note's whole file, header included; a `conflict` unless `replaced` is still its `source`.

<a id="interface-markRead"></a>

**`markRead`** · `genai-host/src/zettelkasten/store.ts:144-157` · function · ×1 files · ×1 uses

```ts
export function markRead(name: string): Promise<void>
```

Mark the note as read by the user, which leaves its date of change.

<a id="interface-moveNote"></a>

**`moveNote`** · `genai-host/src/zettelkasten/store.ts:166-174` · function · ×1 files · ×1 uses

```ts
export function moveNote(name: string, folder: string): Promise<void>
```

The folder is created when it is missing; "" makes the note unsorted.

<a id="interface-readImage"></a>

**`readImage`** · `genai-host/src/zettelkasten/store.ts:216-222` · function · ×1 files · ×1 uses

```ts
export async function readImage(name: string): Promise<{ data: string }>
```

`data` is base64.

<a id="interface-readNote"></a>

**`readNote`** · `genai-host/src/zettelkasten/store.ts:116-120` · function · ×1 files · ×1 uses

```ts
export async function readNote(name: string): Promise<Note>
```

<a id="interface-renameFolder"></a>

**`renameFolder`** · `genai-host/src/zettelkasten/store.ts:183-191` · function · ×1 files · ×1 uses

```ts
export function renameFolder(name: string, to: string): Promise<void>
```

<a id="interface-saveImage"></a>

**`saveImage`** · `genai-host/src/zettelkasten/store.ts:205-213` · function · ×1 files · ×1 uses

```ts
export async function saveImage(name: string, data: string): Promise<{ reference: string }>
```

Store a PNG (base64); `reference` is the Markdown that shows it in any note.

<a id="interface-saveNote"></a>

**`saveNote`** · `genai-host/src/zettelkasten/store.ts:123-131` · function · ×1 files · ×1 uses

```ts
export function saveNote(text: NoteText, { folder = "", tags = [] }: { folder?: string; tags?: string[] } = {}): Promise<string>
```

Store a new note as unread and return its name, made from its title. Its folder is created when it is missing.

<a id="interface-tagsIn"></a>

**`tagsIn`** · `genai-host/src/zettelkasten/store.ts:76-80` · function · ×1 files · ×1 uses

```ts
export function tagsIn(value: unknown): string[]
```

The tags in a list or a text separated by commas, with or without `#`; what cannot be a tag is left out.

<a id="interface-Note"></a>

**`Note`** · `genai-host/src/zettelkasten/store.ts:44` · type · ×0 files · ×0 uses

```ts
export type Note
```

`source` is the whole file as it is on disk, header included.
