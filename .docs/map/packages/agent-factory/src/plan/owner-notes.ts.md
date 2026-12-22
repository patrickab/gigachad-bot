# `packages/agent-factory/src/plan/owner-notes.ts`

The plan's owner notes (contract `owner-notes`): `owner-notes.md` in the plan's store, what the owner of the change…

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
| [`appendOwnerNotes`](#interface-appendOwnerNotes) | function | ×1 | ×2 | Appends the owner entries of `waves` to the plan's owner notes, creating the file with its four sections when the first… | `packages/agent-factory/src/plan/owner-notes.ts:57-70` |
| [`ownerNotesPath`](#interface-ownerNotesPath) | constant | ×1 | ×1 |  | `packages/agent-factory/src/plan/owner-notes.ts:25` |

<a id="interface-appendOwnerNotes"></a>

**`appendOwnerNotes`** · `packages/agent-factory/src/plan/owner-notes.ts:57-70` · function · ×1 files · ×2 uses

```ts
export async function appendOwnerNotes(store: string, waves: readonly WaveFile[]): Promise<number>
```

Appends the owner entries of `waves` to the plan's owner notes, creating the file with its four sections when the
first entry comes; answers how many it appended.

<a id="interface-ownerNotesPath"></a>

**`ownerNotesPath`** · `packages/agent-factory/src/plan/owner-notes.ts:25` · constant · ×1 files · ×1 uses

```ts
export const ownerNotesPath
```
