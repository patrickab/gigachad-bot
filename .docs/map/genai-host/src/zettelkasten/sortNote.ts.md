# `genai-host/src/zettelkasten/sortNote.ts`

Picks folder and tags for a new zettelkasten note by asking the cheap model and reading its text answer.

Consumes:
- The folders, note titles and tags of the zettelkasten store
- A function that asks a model one question and returns plain text

Provides:
- A folder and at most three tags; on a failed or unusable answer the note stays unsorted (or keeps the folder the user named) without an error for the caller

Facts:
- The answer is requested as two lines, `Folder:` and `Tags:`, and read by regex: the last labelled occurrence wins, because small models explain themselves first
- A folder without a label is taken from the whole answer minus the tags lines, and only when it can be a folder name

## Directory

- [`genai-host/src/zettelkasten/`](../zettelkasten.md)

## Imports

- [`genai-host/src/zettelkasten/store.ts`](store.ts.md)

## Imported by

- [`genai-host/src/tools/zettelkasten.ts`](../tools/zettelkasten.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`sortNote`](#interface-sortNote) | function | ×1 | ×1 | The tags for `note` and its folder, an existing or a new one: `named` when the user named one, "" when `ask` gave none. | `genai-host/src/zettelkasten/sortNote.ts:14-25` |
| [`Sorting`](#interface-Sorting) | type | ×0 | ×0 |  | `genai-host/src/zettelkasten/sortNote.ts:11` |

<a id="interface-sortNote"></a>

**`sortNote`** · `genai-host/src/zettelkasten/sortNote.ts:14-25` · function · ×1 files · ×1 uses

```ts
export async function sortNote(note: NoteText, named: string, ask: (request: string) => Promise<string>): Promise<Sorting>
```

The tags for `note` and its folder, an existing or a new one: `named` when the user named one, "" when `ask` gave none.

<a id="interface-Sorting"></a>

**`Sorting`** · `genai-host/src/zettelkasten/sortNote.ts:11` · type · ×0 files · ×0 uses

```ts
export type Sorting
```
