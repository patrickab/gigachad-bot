# `genai-host/src/zettelkasten`

?

## Parent

- [`genai-host/src/`](../src.md)

## Contents

| Name                                                 | Description |
| ---------------------------------------------------- | --- |
| [`routes.ts`](zettelkasten/routes.ts.md)             | The app's routes to the zettelkasten (`store.ts`), behind the full token by `server.ts`. |
| [`sortNote.ts`](zettelkasten/sortNote.ts.md)         | Which folder and tags a new zettelkasten note gets: what the cheap model is asked, and how its answer is read. |
| [`store.ts`](zettelkasten/store.ts.md)               | The user's zettelkasten: Markdown notes sorted into folders, written by agents and read by the user in the app. |
| [`writeRequest.ts`](zettelkasten/writeRequest.ts.md) | What a thread's model is asked when it writes a zettelkasten note, and how its answer is read. |

## Imports from

- [`genai-host/src/`](../src.md)

## Imported by

- [`genai-host/src/`](../src.md)
- [`genai-host/src/tools/`](tools.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Note`](zettelkasten/store.ts.md#interface-Note) | type | ×1 | ×2 | `source` is the whole file as it is on disk, header included. | `genai-host/src/zettelkasten/store.ts:57` |
| [`NoteEntry`](zettelkasten/store.ts.md#interface-NoteEntry) | type | ×1 | ×1 |  | `genai-host/src/zettelkasten/store.ts:41-55` |
| [`ZettelkastenError`](zettelkasten/store.ts.md#interface-ZettelkastenError) | class | ×1 | ×1 |  | `genai-host/src/zettelkasten/store.ts:60-64` |
| [`canBeFolder`](zettelkasten/store.ts.md#interface-canBeFolder) | function | ×1 | ×1 | Whether a note can go into `name`: a folder there is, or a name a new one can get. | `genai-host/src/zettelkasten/store.ts:80-83` |
| [`handleZettelkasten`](zettelkasten/routes.ts.md#interface-handleZettelkasten) | function | ×1 | ×1 | The answer to a `/zettelkasten/*` request, `undefined` for any other path. | `genai-host/src/zettelkasten/routes.ts:43-53` |
| [`listNotes`](zettelkasten/store.ts.md#interface-listNotes) | function | ×1 | ×2 | Every note, the last changed first. | `genai-host/src/zettelkasten/store.ts:69-71` |
| [`moveNote`](zettelkasten/store.ts.md#interface-moveNote) | function | ×1 | ×1 | Put the note into `folder`, created when missing; "" makes it unsorted. | `genai-host/src/zettelkasten/store.ts:177-185` |
| [`noteIn`](zettelkasten/writeRequest.ts.md#interface-noteIn) | function | ×1 | ×1 | The note in the model's answer, undefined when it does not start with a title or holds nothing below its summary. | `genai-host/src/zettelkasten/writeRequest.ts:54-59` |
| [`readNote`](zettelkasten/store.ts.md#interface-readNote) | function | ×1 | ×1 |  | `genai-host/src/zettelkasten/store.ts:112-116` |
| [`saveNote`](zettelkasten/store.ts.md#interface-saveNote) | function | ×1 | ×1 | Store a note as unread and return its name. | `genai-host/src/zettelkasten/store.ts:125-141` |
| [`searchNotes`](zettelkasten/store.ts.md#interface-searchNotes) | function | ×1 | ×1 | The notes that hold every word of `query` in name, title, summary, tags or text, `#word` only as a tag; matches in name… | `genai-host/src/zettelkasten/store.ts:98-108` |
| [`sortNote`](zettelkasten/sortNote.ts.md#interface-sortNote) | function | ×1 | ×1 | The tags for `note` and its folder, an existing or a new one: `named` when the user named one, "" when `ask` gave none. | `genai-host/src/zettelkasten/sortNote.ts:14-25` |
| [`writeRequest`](zettelkasten/writeRequest.ts.md#interface-writeRequest) | function | ×1 | ×1 |  | `genai-host/src/zettelkasten/writeRequest.ts:10-51` |

**`Note`** · `genai-host/src/zettelkasten/store.ts:57` · type · ×1 files · ×2 uses

```ts
export type Note
```

`source` is the whole file as it is on disk, header included.

**`NoteEntry`** · `genai-host/src/zettelkasten/store.ts:41-55` · type · ×1 files · ×1 uses

```ts
export type NoteEntry
```

**`ZettelkastenError`** · `genai-host/src/zettelkasten/store.ts:60-64` · class · ×1 files · ×1 uses

```ts
export class ZettelkastenError extends Error
```

**`canBeFolder`** · `genai-host/src/zettelkasten/store.ts:80-83` · function · ×1 files · ×1 uses

```ts
export async function canBeFolder(name: string): Promise<boolean>
```

Whether a note can go into `name`: a folder there is, or a name a new one can get.

**`handleZettelkasten`** · `genai-host/src/zettelkasten/routes.ts:43-53` · function · ×1 files · ×1 uses

```ts
export async function handleZettelkasten(request: Request, url: URL): Promise<Response | undefined>
```

The answer to a `/zettelkasten/*` request, `undefined` for any other path.

**`listNotes`** · `genai-host/src/zettelkasten/store.ts:69-71` · function · ×1 files · ×2 uses

```ts
export async function listNotes(): Promise<NoteEntry[]>
```

Every note, the last changed first.

**`moveNote`** · `genai-host/src/zettelkasten/store.ts:177-185` · function · ×1 files · ×1 uses

```ts
export function moveNote(name: string, folder: string): Promise<void>
```

Put the note into `folder`, created when missing; "" makes it unsorted.

**`noteIn`** · `genai-host/src/zettelkasten/writeRequest.ts:54-59` · function · ×1 files · ×1 uses

```ts
export function noteIn(answer: string): NoteText | undefined
```

The note in the model's answer, undefined when it does not start with a title or holds nothing below its summary.

**`readNote`** · `genai-host/src/zettelkasten/store.ts:112-116` · function · ×1 files · ×1 uses

```ts
export async function readNote(name: string): Promise<Note>
```

**`saveNote`** · `genai-host/src/zettelkasten/store.ts:125-141` · function · ×1 files · ×1 uses

```ts
export function saveNote(text: NoteText, { folder = "", tags = [], replaced }: { folder?: string; tags?: string[]; replaced?: Note } = {}): Promise<string>
```

Store a note as unread and return its name.

- A new note is named after its title, a taken name gets a number; its folder is created when it is missing
- `replaced` is the note as the caller read it, which keeps its folder and tags: `conflict` when its title, summary or text
  changed since, `not_found` when it is gone

**`searchNotes`** · `genai-host/src/zettelkasten/store.ts:98-108` · function · ×1 files · ×1 uses

```ts
export async function searchNotes(query: string): Promise<NoteEntry[]>
```

The notes that hold every word of `query` in name, title, summary, tags or text, `#word` only as a tag; matches in name or title come first.

**`sortNote`** · `genai-host/src/zettelkasten/sortNote.ts:14-25` · function · ×1 files · ×1 uses

```ts
export async function sortNote(note: NoteText, named: string, ask: (request: string) => Promise<string>): Promise<Sorting>
```

The tags for `note` and its folder, an existing or a new one: `named` when the user named one, "" when `ask` gave none.

**`writeRequest`** · `genai-host/src/zettelkasten/writeRequest.ts:10-51` · function · ×1 files · ×1 uses

```ts
export function writeRequest({ topic, focus, revised, others }: NoteRequest): string
```
