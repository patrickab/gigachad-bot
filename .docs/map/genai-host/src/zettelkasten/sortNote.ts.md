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

- [`genai-host/src/json.ts`](../json.ts.md)
- [`genai-host/src/zettelkasten/store.ts`](store.ts.md)

## Imported by

- [`genai-host/src/tools/zettelkasten.ts`](../tools/zettelkasten.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`sortNote`](#interface-sortNote) | function | ×1 | ×1 | The tags and folder for `note`: `named` unless it is "", else an existing or a new one. Without a usable answer the… | `genai-host/src/zettelkasten/sortNote.ts:12-23` |
| [`Sorting`](#interface-Sorting) | type | ×0 | ×0 |  | `genai-host/src/zettelkasten/sortNote.ts:9` |

<a id="interface-sortNote"></a>

**`sortNote`** · `genai-host/src/zettelkasten/sortNote.ts:12-23` · function · ×1 files · ×1 uses

```ts
export async function sortNote(note: NoteText, named: string, ask: (request: string) => Promise<string>): Promise<Sorting>
```

The tags and folder for `note`: `named` unless it is "", else an existing or a new one. Without a usable answer the note gets no tags and stays unsorted ("").

<a id="interface-Sorting"></a>

**`Sorting`** · `genai-host/src/zettelkasten/sortNote.ts:9` · type · ×0 files · ×0 uses

```ts
export type Sorting
```
