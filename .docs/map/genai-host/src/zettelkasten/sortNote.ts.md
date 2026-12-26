# `genai-host/src/zettelkasten/sortNote.ts`

Which folder and tags a new zettelkasten note gets: what the cheap model is asked, and how its answer is read.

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
