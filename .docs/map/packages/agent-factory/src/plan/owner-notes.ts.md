# `packages/agent-factory/src/plan/owner-notes.ts`

Writes a plan's owner notes: what the person who asked for the change can now do, should know and must decide.

Each wave's closing holds entries meant for the owner of the change. When a plan lands on its target branch, the entries of the newly landed waves are added to one Markdown file that the supervisor also edits by hand.

Consumes:
- The owner entries of a wave's last `orchestrated` event, which restates the whole closing

Provides:
- Entries sorted under four fixed sections, and the number appended
- The owner entries of one wave, which a landing counts for its card
- The path of the notes file, for the plan's card

Invariants:
- Existing lines are never rewritten: the file holds hand edits
- The caller passes each wave to exactly one landing: nothing here detects an entry that was added before

State:
- `owner-notes.md` in the plan's store, created with the first entry

Facts:
- Sections are found by their exact heading line: a heading edited by hand counts as removed and is written again
- A wave closed before entries carried an audience contributes nothing

## Directory

- [`packages/agent-factory/src/plan/`](../plan.md)

## Imports

- [`packages/agent-factory/src/base/store.ts`](../base/store.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)

## Imported by

- [`packages/agent-factory/src/plan/plan-landing.ts`](plan-landing.ts.md)
- [`packages/agent-factory/src/views/plan-card.ts`](../views/plan-card.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ownerNotesPath`](#interface-ownerNotesPath) | constant | ×2 | ×2 |  | `packages/agent-factory/src/plan/owner-notes.ts:25` |
| [`appendOwnerNotes`](#interface-appendOwnerNotes) | function | ×1 | ×2 | Appends the owner entries of `waves` to the plan's owner notes, creating the file with its four sections when the first… | `packages/agent-factory/src/plan/owner-notes.ts:57-70` |
| [`waveOwnerNotes`](#interface-waveOwnerNotes) | function | ×1 | ×1 | The owner entries of the wave's closing; [] without one or written before entries carried an audience. | `packages/agent-factory/src/plan/owner-notes.ts:28-32` |

<a id="interface-ownerNotesPath"></a>

**`ownerNotesPath`** · `packages/agent-factory/src/plan/owner-notes.ts:25` · constant · ×2 files · ×2 uses

```ts
export const ownerNotesPath
```

<a id="interface-appendOwnerNotes"></a>

**`appendOwnerNotes`** · `packages/agent-factory/src/plan/owner-notes.ts:57-70` · function · ×1 files · ×2 uses

```ts
export async function appendOwnerNotes(store: string, waves: readonly WaveFile[]): Promise<number>
```

Appends the owner entries of `waves` to the plan's owner notes, creating the file with its four sections when the
first entry comes; answers how many it appended.

<a id="interface-waveOwnerNotes"></a>

**`waveOwnerNotes`** · `packages/agent-factory/src/plan/owner-notes.ts:28-32` · function · ×1 files · ×1 uses

```ts
export function waveOwnerNotes(wave: WaveFile): OwnerNote[]
```

The owner entries of the wave's closing; [] without one or written before entries carried an audience.
