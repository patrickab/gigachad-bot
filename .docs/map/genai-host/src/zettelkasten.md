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
| [`canBeFolder`](zettelkasten/store.ts.md#interface-canBeFolder) | function | ×1 | ×1 | Whether a note can go into `name`: a folder there is, or a name a new one can get. | `genai-host/src/zettelkasten/store.ts:80-83` |
| [`handleZettelkasten`](zettelkasten/routes.ts.md#interface-handleZettelkasten) | function | ×1 | ×1 | The answer to a `/zettelkasten/*` request, `undefined` for any other path. | `genai-host/src/zettelkasten/routes.ts:43-53` |
| [`listNotes`](zettelkasten/store.ts.md#interface-listNotes) | function | ×1 | ×2 | Every note, the last changed first. | `genai-host/src/zettelkasten/store.ts:69-71` |
| [`noteIn`](zettelkasten/writeRequest.ts.md#interface-noteIn) | function | ×1 | ×1 | The note in the model's answer, undefined when it does not start with a title or holds nothing below its summary. | `genai-host/src/zettelkasten/writeRequest.ts:45-50` |
| [`saveNote`](zettelkasten/store.ts.md#interface-saveNote) | function | ×1 | ×1 | Store a new note as unread and return its name, made from its title; a taken name gets a number. Its folder is created… | `genai-host/src/zettelkasten/store.ts:135-143` |
| [`searchNotes`](zettelkasten/store.ts.md#interface-searchNotes) | function | ×1 | ×1 | The notes that match every term of `query`; terms are separated by spaces, matches in path, tags or title come first. | `genai-host/src/zettelkasten/store.ts:104-116` |
| [`sortNote`](zettelkasten/sortNote.ts.md#interface-sortNote) | function | ×1 | ×1 | The tags for `note` and its folder, an existing or a new one: `named` when the user named one, "" when `ask` gave none. | `genai-host/src/zettelkasten/sortNote.ts:14-25` |
| [`writeRequest`](zettelkasten/writeRequest.ts.md#interface-writeRequest) | function | ×1 | ×1 |  | `genai-host/src/zettelkasten/writeRequest.ts:11-42` |
| [`zettelkastenDir`](zettelkasten/store.ts.md#interface-zettelkastenDir) | constant | ×1 | ×1 | "ZK" is short for zettelkasten, German for a box of linked notes. | `genai-host/src/zettelkasten/store.ts:66` |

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

**`noteIn`** · `genai-host/src/zettelkasten/writeRequest.ts:45-50` · function · ×1 files · ×1 uses

```ts
export function noteIn(answer: string): NoteText | undefined
```

The note in the model's answer, undefined when it does not start with a title or holds nothing below its summary.

**`saveNote`** · `genai-host/src/zettelkasten/store.ts:135-143` · function · ×1 files · ×1 uses

```ts
export function saveNote(text: NoteText, { folder = "", tags = [] }: { folder?: string; tags?: string[] } = {}): Promise<string>
```

Store a new note as unread and return its name, made from its title; a taken name gets a number. Its folder is created when it is missing.

**`searchNotes`** · `genai-host/src/zettelkasten/store.ts:104-116` · function · ×1 files · ×1 uses

```ts
export async function searchNotes(query: string): Promise<NoteEntry[]>
```

The notes that match every term of `query`; terms are separated by spaces, matches in path, tags or title come first.

- A term is a regular expression, whatever the case, so `|` is an "or" within it. One that is no valid expression is taken literally
- It is matched against `/folder/name #tag #tag`, title, summary and text as one, so `/databases` finds a folder and
  `#raft` a tag without a syntax of their own; a text that holds the same characters matches too

**`sortNote`** · `genai-host/src/zettelkasten/sortNote.ts:14-25` · function · ×1 files · ×1 uses

```ts
export async function sortNote(note: NoteText, named: string, ask: (request: string) => Promise<string>): Promise<Sorting>
```

The tags for `note` and its folder, an existing or a new one: `named` when the user named one, "" when `ask` gave none.

**`writeRequest`** · `genai-host/src/zettelkasten/writeRequest.ts:11-42` · function · ×1 files · ×1 uses

```ts
export function writeRequest({ topic, focus, others }: NoteRequest): string
```

**`zettelkastenDir`** · `genai-host/src/zettelkasten/store.ts:66` · constant · ×1 files · ×1 uses

```ts
export const zettelkastenDir
```

"ZK" is short for zettelkasten, German for a box of linked notes.
