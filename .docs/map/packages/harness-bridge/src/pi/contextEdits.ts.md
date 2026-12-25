# `packages/harness-bridge/src/pi/contextEdits.ts`

Turns Pi's records of folded or pruned context into transcript items that show what was summarized away.

The pi-context-prune extension shortens a conversation by folding turns into a summary or pruning tool outputs, and records this as custom messages. The transcript mapping hands each such record here, with the items and fold records before it, to get items naming the affected range or tool calls.

Consumes:
- pi-context-prune's `context-fold` and `context-prune-summary` records: summary as content, the rest as details
- The session's earlier transcript items and earlier fold records, oldest first

Provides:
- One item per prune record and one per fold, or nothing for a record that does not resolve

Invariants:
- A fold that does not resolve leaves its whole record unmapped, never mapped to a wrong range
- A malformed optional detail (title, ledger, character counts, children) is dropped alone and never unmaps the record
- Items already mapped are never changed by a later record

Facts:
- Pi names a fold's range by 1-based numbers of user messages, so resolution counts user items; recorded times only cross-check the count
- The first fold of a record takes the record's item id, later ones get `#fold-<n>` appended
- Freed tokens are estimated from characters and marked so; null when a pruned call's result is not among the earlier items
- A pruned call id with several earlier results counts the latest; the search runs from the end because pruned calls lie shortly before their record
- Ledger entries superseded by any fold up to the current record are left out, also in nested children
- Older records hold a single fold directly in their details instead of a list

## Directory

- [`packages/harness-bridge/src/pi/`](../pi.md)

## Imports

- [`packages/harness-bridge/src/contextBreakdown.ts`](../contextBreakdown.ts.md)
- [`packages/harness-bridge/src/values.ts`](../values.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/transcriptItems.ts`](transcriptItems.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ContextEditRecord`](#interface-ContextEditRecord) | type | ×1 | ×3 | A fold or prune record: the custom message's content and details, with the header its items take. | `packages/harness-bridge/src/pi/contextEdits.ts:38-43` |
| [`contextEditItems`](#interface-contextEditItems) | function | ×1 | ×1 | The record's `context_folded` / `context_pruned` items; `undefined` when it does not resolve. `precedingItems`: the… | `packages/harness-bridge/src/pi/contextEdits.ts:90-104` |
| [`isContextEditRecord`](#interface-isContextEditRecord) | function | ×1 | ×1 |  | `packages/harness-bridge/src/pi/contextEdits.ts:76-78` |
| [`isFoldRecord`](#interface-isFoldRecord) | function | ×1 | ×1 | Whether the record is a fold record, which later fold records read (`earlierFoldRecords`). | `packages/harness-bridge/src/pi/contextEdits.ts:81-83` |
| [`FoldSpan`](#interface-FoldSpan) | type | ×0 | ×0 | One fold of a fold record: Pi's turn numbers and, where recorded, the times (ms) of their user messages. | `packages/harness-bridge/src/pi/contextEdits.ts:46` |

<a id="interface-ContextEditRecord"></a>

**`ContextEditRecord`** · `packages/harness-bridge/src/pi/contextEdits.ts:38-43` · type · ×1 files · ×3 uses

```ts
export type ContextEditRecord
```

A fold or prune record: the custom message's content and details, with the header its items take.

<a id="interface-contextEditItems"></a>

**`contextEditItems`** · `packages/harness-bridge/src/pi/contextEdits.ts:90-104` · function · ×1 files · ×1 uses

```ts
export function contextEditItems(
  record: ContextEditRecord,
  precedingItems: readonly TranscriptItem[],
  earlierFoldRecords: readonly ContextEditRecord[],
): TranscriptItem[] | undefined
```

The record's `context_folded` / `context_pruned` items; `undefined` when it does not resolve.
`precedingItems`: the session's transcript items before the record, oldest first.
`earlierFoldRecords`: the session's fold records before it, oldest first.

<a id="interface-isContextEditRecord"></a>

**`isContextEditRecord`** · `packages/harness-bridge/src/pi/contextEdits.ts:76-78` · function · ×1 files · ×1 uses

```ts
export function isContextEditRecord(customType: string): boolean
```

<a id="interface-isFoldRecord"></a>

**`isFoldRecord`** · `packages/harness-bridge/src/pi/contextEdits.ts:81-83` · function · ×1 files · ×1 uses

```ts
export function isFoldRecord(customType: string): boolean
```

Whether the record is a fold record, which later fold records read (`earlierFoldRecords`).

<a id="interface-FoldSpan"></a>

**`FoldSpan`** · `packages/harness-bridge/src/pi/contextEdits.ts:46` · type · ×0 files · ×0 uses

```ts
export type FoldSpan
```

One fold of a fold record: Pi's turn numbers and, where recorded, the times (ms) of their user messages.
