# `packages/harness-bridge/src/pi/contextEdits.ts`

Maps pi-context-prune fold and prune custom messages of a Pi session file into context_folded and context_pruned items.

Pure: transcriptItems.ts calls it per record with the earlier items and fold records. A record that does not resolve is left unmapped rather than given a wrong range.

Consumes:
- custom_message records with customType context-fold / context-prune-summary
- CHARACTERS_PER_TOKEN from src/contextBreakdown.ts

Provides:
- contextEditItems, isContextEditRecord, isFoldRecord, ContextEditRecord, FoldSpan

Invariants:
- Earlier items are never changed: each item is mapped once from the records before it
- Freed tokens counted from characters are ceil(characters / 4) and marked freedTokensEstimated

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
| [`ContextEditRecord`](#interface-ContextEditRecord) | type | ×1 | ×3 | A fold or prune record: the custom message's content and details, with the header its items take. | `packages/harness-bridge/src/pi/contextEdits.ts:37-42` |
| [`contextEditItems`](#interface-contextEditItems) | function | ×1 | ×1 | The record's `context_folded` / `context_pruned` items; `undefined` when it does not resolve. `precedingItems`: the… | `packages/harness-bridge/src/pi/contextEdits.ts:89-103` |
| [`isContextEditRecord`](#interface-isContextEditRecord) | function | ×1 | ×1 |  | `packages/harness-bridge/src/pi/contextEdits.ts:75-77` |
| [`isFoldRecord`](#interface-isFoldRecord) | function | ×1 | ×1 | Whether the record is a fold record, which later fold records read (`earlierFoldRecords`). | `packages/harness-bridge/src/pi/contextEdits.ts:80-82` |
| [`FoldSpan`](#interface-FoldSpan) | type | ×0 | ×0 | One fold of a fold record: Pi's turn numbers and, where recorded, the times (ms) of their user messages. | `packages/harness-bridge/src/pi/contextEdits.ts:45` |

<a id="interface-ContextEditRecord"></a>

**`ContextEditRecord`** · `packages/harness-bridge/src/pi/contextEdits.ts:37-42` · type · ×1 files · ×3 uses

```ts
export type ContextEditRecord
```

A fold or prune record: the custom message's content and details, with the header its items take.

<a id="interface-contextEditItems"></a>

**`contextEditItems`** · `packages/harness-bridge/src/pi/contextEdits.ts:89-103` · function · ×1 files · ×1 uses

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

**`isContextEditRecord`** · `packages/harness-bridge/src/pi/contextEdits.ts:75-77` · function · ×1 files · ×1 uses

```ts
export function isContextEditRecord(customType: string): boolean
```

<a id="interface-isFoldRecord"></a>

**`isFoldRecord`** · `packages/harness-bridge/src/pi/contextEdits.ts:80-82` · function · ×1 files · ×1 uses

```ts
export function isFoldRecord(customType: string): boolean
```

Whether the record is a fold record, which later fold records read (`earlierFoldRecords`).

<a id="interface-FoldSpan"></a>

**`FoldSpan`** · `packages/harness-bridge/src/pi/contextEdits.ts:45` · type · ×0 files · ×0 uses

```ts
export type FoldSpan
```

One fold of a fold record: Pi's turn numbers and, where recorded, the times (ms) of their user messages.
