# `genai-host/src/tools/zettelkasten.ts`

The agent tools that search the user's notes (zettelkasten) and write new ones.

A new note is written by the calling thread's model beside its conversation, so neither chat nor agent context holds its text; the tool answers at once and the thread later gets a link or an error notice.

Consumes:
- The note store, the cheap model for folder and tags, and the thread's model asked aside
- Engine and backend answering for the thread: a write waits until both do before asking the model and before showing the link
- The tool lifecycle: interrupted writes are resumed at the start and writes under way are marked as interrupted at shutdown
- GIGACHAD_ZK_ABSOLUTE_PATHS, which previews set so search answers real paths

Provides:
- Search answering `$ZK_ROOT/...` paths, which `extensions/zettelkasten.ts` resolves for the agents' file tools
- Writing a new note in the background
- Finishing at the next start the writes a stop interrupted: an unstored note is written, a stored one only gets its link

Invariants:
- A write leaves the state file only once it succeeded or its failure reached the thread
- The `onClose` hook runs before anything a write needs is closed, so a write failing from then on stays recorded
- The agent is told of a failed write too, because it has already said the note is on its way
- A note whose sorting failed because of a stop is not saved unsorted; the next start writes it again

State:
- zettelkasten-writes.json in the tool state directory: each unfinished write by its status key, with what is needed to finish it, the stored note or the untold failure

Facts:
- An entry without a role, as an older genai-host wrote it, cannot be finished and is reported as lost
- An engine answer `unavailable` to the model question is retried at most 3 times, since the engine also says it for failures of its own
- A failure whose notice could not be delivered is stored and reported at the next start without writing the note again
- A note saved but not yet marked as stored in the state file is written again by the next start
- `extensions/zettelkasten.ts` marks notes the agents change with `edit` or `write` as unread, not those changed through bash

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
