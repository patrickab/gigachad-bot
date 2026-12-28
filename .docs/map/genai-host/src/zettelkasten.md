# `genai-host/src/zettelkasten`

Stores and searches the user's notes (zettelkasten), Markdown files on disk, and serves them to the app.

A zettelkasten is a box of linked notes; here they are Markdown files in folders one level deep, which the user also edits by hand or with Obsidian. `routes.ts` serves them to the app over HTTP and `store.ts` does the reading and writing, so the app and the agent tools work on the same files; a search matches in a process of its own, which is killed when a search expression runs too long. For a new note an agent tool has the thread's model write it (`writeRequest.ts`) and a cheap model pick folder and tags (`sortNote.ts`). The Pi extension for note paths loads `noteFile.ts`, which therefore must not need Bun.

## Boundaries

- What counts as a note link outside code is decided both in store.ts and in src/frontend/features/zettelkasten/noteLinks.ts: a changed rule needs a case in genai-host/test/noteLinkCases.json, which both sides' tests read

## Parent

- [`genai-host/src/`](../src.md)

## Contents

| Name                                                 | Description |
| ---------------------------------------------------- | --- |
| [`matchNotes.ts`](zettelkasten/matchNotes.ts.md)     | A separate program that matches notes against search terms, so a runaway search expression cannot block genai-host. |
| [`noteFile.ts`](zettelkasten/noteFile.ts.md)         | Where the zettelkasten lies and how a note's file holds its header and its unread mark. |
| [`routes.ts`](zettelkasten/routes.ts.md)             | The HTTP routes under `/zettelkasten/`, through which the app lists, searches, reads and changes notes, folders and… |
| [`sortNote.ts`](zettelkasten/sortNote.ts.md)         | Picks folder and tags for a new zettelkasten note by asking the cheap model and reading its text answer. |
| [`store.ts`](zettelkasten/store.ts.md)               | Reads, searches and changes the user's zettelkasten, Markdown notes in one level of folders. |
| [`writeRequest.ts`](zettelkasten/writeRequest.ts.md) | Words the request for a new zettelkasten note to a thread's model and splits its Markdown answer into the note. |

## Imports from

- [`genai-host/src/`](../src.md)

## Imported by

- [`genai-host/extensions/`](../extensions.md)
- [`genai-host/src/`](../src.md)
- [`genai-host/src/tools/`](tools.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`zettelkastenDir`](zettelkasten/noteFile.ts.md#interface-zettelkastenDir) | constant | ×2 | ×2 | "ZK" is short for zettelkasten, German for a box of linked notes. | `genai-host/src/zettelkasten/noteFile.ts:12` |
| [`canBeFolder`](zettelkasten/store.ts.md#interface-canBeFolder) | function | ×1 | ×1 | Whether `name` is a folder or can become one. | `genai-host/src/zettelkasten/store.ts:49-52` |
| [`handleZettelkasten`](zettelkasten/routes.ts.md#interface-handleZettelkasten) | function | ×1 | ×1 | The answer to a `/zettelkasten/*` request, `undefined` for any other path. | `genai-host/src/zettelkasten/routes.ts:47-57` |
| [`listNotes`](zettelkasten/store.ts.md#interface-listNotes) | function | ×1 | ×2 | The last changed first. | `genai-host/src/zettelkasten/store.ts:38-40` |
| [`noteIn`](zettelkasten/writeRequest.ts.md#interface-noteIn) | function | ×1 | ×1 | The note in the model's answer, undefined when it does not start with a title or holds nothing below its summary. | `genai-host/src/zettelkasten/writeRequest.ts:43-48` |
| [`saveNote`](zettelkasten/store.ts.md#interface-saveNote) | function | ×1 | ×1 | Store a new note as unread and return its name, made from its title. Its folder is created when it is missing. | `genai-host/src/zettelkasten/store.ts:107-115` |
| [`searchNotes`](zettelkasten/store.ts.md#interface-searchNotes) | function | ×1 | ×1 | The notes that match every term of `query`; terms are separated by spaces, matches in path, tags or title come first. | `genai-host/src/zettelkasten/store.ts:73-81` |
| [`sortNote`](zettelkasten/sortNote.ts.md#interface-sortNote) | function | ×1 | ×1 | The tags and folder for `note`: `named` unless it is "", else an existing or a new one. Without a usable answer the… | `genai-host/src/zettelkasten/sortNote.ts:11-22` |
| [`withUnreadMark`](zettelkasten/noteFile.ts.md#interface-withUnreadMark) | function | ×1 | ×1 | `source` marked as unread, the rest of it unchanged; a header that holds no entries is left alone. | `genai-host/src/zettelkasten/noteFile.ts:21-29` |
| [`writeRequest`](zettelkasten/writeRequest.ts.md#interface-writeRequest) | function | ×1 | ×1 | The answer is asked for as Markdown, not JSON, whose escaping would break formulas and code. | `genai-host/src/zettelkasten/writeRequest.ts:9-40` |

**`zettelkastenDir`** · `genai-host/src/zettelkasten/noteFile.ts:12` · constant · ×2 files · ×2 uses

```ts
export const zettelkastenDir
```

"ZK" is short for zettelkasten, German for a box of linked notes.

**`canBeFolder`** · `genai-host/src/zettelkasten/store.ts:49-52` · function · ×1 files · ×1 uses

```ts
export async function canBeFolder(name: string): Promise<boolean>
```

Whether `name` is a folder or can become one.

**`handleZettelkasten`** · `genai-host/src/zettelkasten/routes.ts:47-57` · function · ×1 files · ×1 uses

```ts
export async function handleZettelkasten(request: Request, url: URL): Promise<Response | undefined>
```

The answer to a `/zettelkasten/*` request, `undefined` for any other path.

**`listNotes`** · `genai-host/src/zettelkasten/store.ts:38-40` · function · ×1 files · ×2 uses

```ts
export async function listNotes(): Promise<NoteEntry[]>
```

The last changed first.

**`noteIn`** · `genai-host/src/zettelkasten/writeRequest.ts:43-48` · function · ×1 files · ×1 uses

```ts
export function noteIn(answer: string): NoteText | undefined
```

The note in the model's answer, undefined when it does not start with a title or holds nothing below its summary.

**`saveNote`** · `genai-host/src/zettelkasten/store.ts:107-115` · function · ×1 files · ×1 uses

```ts
export function saveNote(text: NoteText, { folder = "", tags = [] }: { folder?: string; tags?: string[] } = {}): Promise<string>
```

Store a new note as unread and return its name, made from its title. Its folder is created when it is missing.

**`searchNotes`** · `genai-host/src/zettelkasten/store.ts:73-81` · function · ×1 files · ×1 uses

```ts
export async function searchNotes(query: string): Promise<NoteEntry[]>
```

The notes that match every term of `query`; terms are separated by spaces, matches in path, tags or title come first.

- A term is a regular expression, whatever the case, so `|` is an "or" within it. One that is no valid expression is taken literally
- It is matched against `/folder/name #tag #tag`, title, summary and text as one, so `/databases` finds a folder and `#raft` a tag
- A search that takes too long is refused as `invalid`

**`sortNote`** · `genai-host/src/zettelkasten/sortNote.ts:11-22` · function · ×1 files · ×1 uses

```ts
export async function sortNote(note: NoteText, named: string, ask: (request: string) => Promise<string>): Promise<Sorting>
```

The tags and folder for `note`: `named` unless it is "", else an existing or a new one. Without a usable answer the note gets no tags and stays unsorted ("").

**`withUnreadMark`** · `genai-host/src/zettelkasten/noteFile.ts:21-29` · function · ×1 files · ×1 uses

```ts
export function withUnreadMark(source: string): string
```

`source` marked as unread, the rest of it unchanged; a header that holds no entries is left alone.

**`writeRequest`** · `genai-host/src/zettelkasten/writeRequest.ts:9-40` · function · ×1 files · ×1 uses

```ts
export function writeRequest({ topic, focus, others }: NoteRequest): string
```

The answer is asked for as Markdown, not JSON, whose escaping would break formulas and code.
