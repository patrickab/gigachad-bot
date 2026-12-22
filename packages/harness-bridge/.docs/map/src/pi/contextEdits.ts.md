# `src/pi/contextEdits.ts`

Maps pi-context-prune's fold and prune custom_message records to context_folded / context_pruned transcript items.

Pure. Ported from src/t3/contextEdits.ts, never imported from it. Concerns the extension's records (customType context-fold, context-prune-summary), not Pi 1.11's own context_edit entry type.

Consumes:
- fold/prune record content and details (custom_message of customType context-fold / context-prune-summary)
- earlier transcript items and fold records, gathered by transcriptItems.ts
- CHARACTERS_PER_TOKEN of src/contextBreakdown.ts

Provides:
- contextEditItems(record, precedingItems, earlierFoldRecords) -> items or undefined
- isContextEditRecord, isFoldRecord

Invariants:
- a fold that does not resolve leaves its whole record unmapped, never a wrong range
- freed tokens counted from characters are ceil(chars/4) and marked estimated

Facts:
- Pi's native context_edit entries (session-manager.ts ContextEditEntry) give no item anywhere in the engine

## Directory

- [`src/pi/`](../pi.md)

## Imports

- [`src/contextBreakdown.ts`](../contextBreakdown.ts.md)

## Imported by

- [`src/pi/transcriptItems.ts`](transcriptItems.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ContextEditRecord`](#interface-ContextEditRecord) | type | ×1 | ×3 | A fold or prune record: the custom message's content and details, with the header its items take. | `src/pi/contextEdits.ts:36-41` |
| [`contextEditItems`](#interface-contextEditItems) | function | ×1 | ×1 | The record's `context_folded` / `context_pruned` items; `undefined` when it does not resolve. `precedingItems`: the… | `src/pi/contextEdits.ts:88-102` |
| [`isContextEditRecord`](#interface-isContextEditRecord) | function | ×1 | ×1 |  | `src/pi/contextEdits.ts:74-76` |
| [`isFoldRecord`](#interface-isFoldRecord) | function | ×1 | ×1 | Whether the record is a fold record, which later fold records read (`earlierFoldRecords`). | `src/pi/contextEdits.ts:79-81` |
| [`FoldSpan`](#interface-FoldSpan) | type | ×0 | ×0 | One fold of a fold record: Pi's turn numbers and, where recorded, the times (ms) of their user messages. | `src/pi/contextEdits.ts:44` |

<a id="interface-ContextEditRecord"></a>

**`ContextEditRecord`** · `src/pi/contextEdits.ts:36-41` · type · ×1 files · ×3 uses

```ts
export type ContextEditRecord
```

A fold or prune record: the custom message's content and details, with the header its items take.

<a id="interface-contextEditItems"></a>

**`contextEditItems`** · `src/pi/contextEdits.ts:88-102` · function · ×1 files · ×1 uses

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

**`isContextEditRecord`** · `src/pi/contextEdits.ts:74-76` · function · ×1 files · ×1 uses

```ts
export function isContextEditRecord(customType: string): boolean
```

<a id="interface-isFoldRecord"></a>

**`isFoldRecord`** · `src/pi/contextEdits.ts:79-81` · function · ×1 files · ×1 uses

```ts
export function isFoldRecord(customType: string): boolean
```

Whether the record is a fold record, which later fold records read (`earlierFoldRecords`).

<a id="interface-FoldSpan"></a>

**`FoldSpan`** · `src/pi/contextEdits.ts:44` · type · ×0 files · ×0 uses

```ts
export type FoldSpan
```

One fold of a fold record: Pi's turn numbers and, where recorded, the times (ms) of their user messages.
