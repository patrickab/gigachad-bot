# `pi-host/src/host/local/turns.ts`

Removing a turn from a session file's entries (conversation unification, wave pi/1).

## Directory

- [`pi-host/src/host/local/`](../local.md)

## Imports

- [`pi-host/src/host/entries.ts`](../entries.ts.md)

## Imported by

- [`pi-host/src/host/local/delete-turn.ts`](delete-turn.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TurnEntry`](#interface-TurnEntry) | type | ×1 | ×8 |  | `pi-host/src/host/local/turns.ts:15` |
| [`removeTurn`](#interface-removeTurn) | function | ×1 | ×1 | `entries` without the turn of `promptEntryId` (`through: "turn"`) or without it and everything after it (`through:… | `pi-host/src/host/local/turns.ts:48-134` |
| [`RemoveThrough`](#interface-RemoveThrough) | type | ×0 | ×0 | `turn` removes one turn, `end` the turn and everything after it (an edit). | `pi-host/src/host/local/turns.ts:18` |
| [`RemoveTurnRefusal`](#interface-RemoveTurnRefusal) | type | ×0 | ×0 | Why a turn cannot be removed: | `pi-host/src/host/local/turns.ts:27` |
| [`RemoveTurnResult`](#interface-RemoveTurnResult) | type | ×0 | ×0 |  | `pi-host/src/host/local/turns.ts:29-31` |

<a id="interface-TurnEntry"></a>

**`TurnEntry`** · `pi-host/src/host/local/turns.ts:15` · type · ×1 files · ×8 uses

```ts
export type TurnEntry
```

<a id="interface-removeTurn"></a>

**`removeTurn`** · `pi-host/src/host/local/turns.ts:48-134` · function · ×1 files · ×1 uses

```ts
export function removeTurn(entries: TurnEntry[], promptEntryId: string, through: RemoveThrough): RemoveTurnResult
```

`entries` without the turn of `promptEntryId` (`through: "turn"`) or without it and everything after it
(`through: "end"`, the entry before the prompt becomes the leaf).

- Side branches rooted in the range go with it, the first surviving entry after it takes the range's parent
- `model_change`, `thinking_level_change` and `session_info` entries in a `turn` range stay, re-linked; so do
  `label` and `context_edit` entries there whose target stays. Every other entry of the range goes
- `label` and `context_edit` entries whose target is gone go too
- A `compaction.firstKeptEntryId` in the range moves to the next surviving entry on the path

<a id="interface-RemoveThrough"></a>

**`RemoveThrough`** · `pi-host/src/host/local/turns.ts:18` · type · ×0 files · ×0 uses

```ts
export type RemoveThrough
```

`turn` removes one turn, `end` the turn and everything after it (an edit).

<a id="interface-RemoveTurnRefusal"></a>

**`RemoveTurnRefusal`** · `pi-host/src/host/local/turns.ts:27` · type · ×0 files · ×0 uses

```ts
export type RemoveTurnRefusal
```

Why a turn cannot be removed:
- `unknown`: no entry has the id
- `not_prompt`: the entry is no user message
- `off_branch`: the prompt is not on the active path, so "the entries after it" are not defined
- `compacted`: a compaction that stays summarized the turn, its content lives on inside the summary

<a id="interface-RemoveTurnResult"></a>

**`RemoveTurnResult`** · `pi-host/src/host/local/turns.ts:29-31` · type · ×0 files · ×0 uses

```ts
export type RemoveTurnResult
```
