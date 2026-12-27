# `genai-host/src/tools/zettelkasten.ts`

The agent tools that search the user's notes (zettelkasten) and write new ones.

A new note is written by the calling thread's model beside its conversation, so neither chat nor agent context holds its text; the tool answers at once and the thread later gets a link or an error notice.

Consumes:
- The note store, the cheap model for folder and tags, and the thread's model asked aside
- GIGACHAD_ZK_ABSOLUTE_PATHS, which previews set so search answers real paths instead of `$ZK_ROOT/...`

Provides:
- Search answering file paths
- Writing a new note in the background
- A report of notes lost to a restart

State:
- zettelkasten-writes.json in the tool state directory: status keys of notes being written

Facts:
- A restart loses a note being written: only its status key and topic are kept, to clear the status and tell user and agent
- `reportLostNotes` works on the instance the production factory created; the server calls it after the tool host started

## Directory

- [`genai-host/src/tools/`](../tools.md)

## Imports

- [`genai-host/src/json.ts`](../json.ts.md)
- [`genai-host/src/tools/deps.ts`](deps.ts.md)
- [`genai-host/src/tools/process.ts`](process.ts.md)
- [`genai-host/src/zettelkasten/sortNote.ts`](../zettelkasten/sortNote.ts.md)
- [`genai-host/src/zettelkasten/store.ts`](../zettelkasten/store.ts.md)
- [`genai-host/src/zettelkasten/writeRequest.ts`](../zettelkasten/writeRequest.ts.md)

## Imported by

- [`genai-host/src/server.ts`](../server.ts.md)
- [`genai-host/src/tools/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`reportLostNotes`](#interface-reportLostNotes) | function | ×1 | ×1 | `ZettelkastenTools.reportLostNotes` of the production tools; call it once the tool server runs. | `genai-host/src/tools/zettelkasten.ts:70-72` |
| [`zettelkastenTools`](#interface-zettelkastenTools) | constant | ×1 | ×1 |  | `genai-host/src/tools/zettelkasten.ts:64-67` |
| [`ZettelkastenTools`](#interface-ZettelkastenTools) | type | ×0 | ×0 |  | `genai-host/src/tools/zettelkasten.ts:56-60` |
| [`createZettelkastenTools`](#interface-createZettelkastenTools) | function | ×0 | ×0 | The tools, with the notes being written kept in the file `writesPath`. | `genai-host/src/tools/zettelkasten.ts:75-167` |

<a id="interface-reportLostNotes"></a>

**`reportLostNotes`** · `genai-host/src/tools/zettelkasten.ts:70-72` · function · ×1 files · ×1 uses

```ts
export async function reportLostNotes(): Promise<void>
```

`ZettelkastenTools.reportLostNotes` of the production tools; call it once the tool server runs.

<a id="interface-zettelkastenTools"></a>

**`zettelkastenTools`** · `genai-host/src/tools/zettelkasten.ts:64-67` · constant · ×1 files · ×1 uses

```ts
export const zettelkastenTools: ToolFactory
```

<a id="interface-ZettelkastenTools"></a>

**`ZettelkastenTools`** · `genai-host/src/tools/zettelkasten.ts:56-60` · type · ×0 files · ×0 uses

```ts
export type ZettelkastenTools
```

<a id="interface-createZettelkastenTools"></a>

**`createZettelkastenTools`** · `genai-host/src/tools/zettelkasten.ts:75-167` · function · ×0 files · ×0 uses

```ts
export function createZettelkastenTools(deps: ToolDeps, writesPath: string): ZettelkastenTools
```

The tools, with the notes being written kept in the file `writesPath`.
