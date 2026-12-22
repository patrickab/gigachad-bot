# `packages/harness-bridge/src/t3/contextEdits.ts`

Maps pi-context-prune fold and prune records stored by the t3 fork into context_folded and context_pruned items.

Pure. Resolves each fold's turn range against the preceding transcript items, estimates freed tokens, nests child folds and ledgers; an unresolvable record stays a plain tool call and result.

Consumes:
- Fork dynamic_tool items named pi.custom/context-fold and pi.custom/context-prune-summary

Provides:
- contextEditItems, isContextEditRecord, isFoldRecord, resolveFoldRange
- CAPABILITIES and UNPROVEN_CAPABILITIES_BY_HARNESS for the operation group
- CHARACTERS_PER_TOKEN

Invariants:
- Earlier items are never changed: each item is mapped once from the records before it

Facts:
- Apart from the record-kind check (toolName here, customType in pi/contextEdits.ts), about 290 lines are identical to pi/contextEdits.ts
- CHARACTERS_PER_TOKEN is also defined in src/contextBreakdown.ts:44; this copy has no importer outside the file

## Directory

- [`packages/harness-bridge/src/t3/`](../t3.md)

## Imports

- [`packages/harness-bridge/src/t3/turnControl.ts`](turnControl.ts.md)

## Imported by

- [`packages/harness-bridge/src/t3/engine.ts`](engine.ts.md)
- [`packages/harness-bridge/src/t3/events.ts`](events.ts.md)
- [`packages/harness-bridge/src/t3/transcript.ts`](transcript.ts.md)
- [`packages/harness-bridge/src/t3/transcriptItems.ts`](transcriptItems.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ContextEditRecord`](#interface-ContextEditRecord) | type | ×2 | ×5 | A fold or prune record as the fork stores it: the custom message's content and details. | `packages/harness-bridge/src/t3/contextEdits.ts:50-55` |
| [`isContextEditRecord`](#interface-isContextEditRecord) | function | ×2 | ×3 |  | `packages/harness-bridge/src/t3/contextEdits.ts:88-90` |
| [`contextEditItems`](#interface-contextEditItems) | function | ×1 | ×1 | The record's `context_folded` / `context_pruned` items; `undefined` when it does not resolve. `precedingItems`: the… | `packages/harness-bridge/src/t3/contextEdits.ts:102-116` |
| [`isFoldRecord`](#interface-isFoldRecord) | function | ×1 | ×1 | Whether the record is a fold record, which later fold records read (`earlierFoldRecords`). | `packages/harness-bridge/src/t3/contextEdits.ts:93-95` |
| [`CAPABILITIES`](#interface-CAPABILITIES) | constant | ×0 | ×0 |  | `packages/harness-bridge/src/t3/contextEdits.ts:37` |
| [`CHARACTERS_PER_TOKEN`](#interface-CHARACTERS_PER_TOKEN) | constant | ×0 | ×0 | Rule of thumb converting characters to estimated tokens; here, not in `contextBreakdown.ts`, to keep the modules… | `packages/harness-bridge/src/t3/contextEdits.ts:35` |
| [`FoldSpan`](#interface-FoldSpan) | type | ×0 | ×0 | One fold of a fold record: Pi's turn numbers and, where recorded, the times (ms) of their user messages. | `packages/harness-bridge/src/t3/contextEdits.ts:58` |
| [`UNPROVEN_CAPABILITIES_BY_HARNESS`](#interface-UNPROVEN_CAPABILITIES_BY_HARNESS) | constant | ×0 | ×0 | Only Pi has pi-context-prune. | `packages/harness-bridge/src/t3/contextEdits.ts:40-43` |
| [`resolveFoldRange`](#interface-resolveFoldRange) | function | ×0 | ×0 | The transcript item ids a fold spans, counted by user items; `undefined` when the turns are not among them or a fold… | `packages/harness-bridge/src/t3/contextEdits.ts:224-248` |

<a id="interface-ContextEditRecord"></a>

**`ContextEditRecord`** · `packages/harness-bridge/src/t3/contextEdits.ts:50-55` · type · ×2 files · ×5 uses

```ts
export type ContextEditRecord
```

A fold or prune record as the fork stores it: the custom message's content and details.

<a id="interface-isContextEditRecord"></a>

**`isContextEditRecord`** · `packages/harness-bridge/src/t3/contextEdits.ts:88-90` · function · ×2 files · ×3 uses

```ts
export function isContextEditRecord(toolName: string | null): boolean
```

<a id="interface-contextEditItems"></a>

**`contextEditItems`** · `packages/harness-bridge/src/t3/contextEdits.ts:102-116` · function · ×1 files · ×1 uses

```ts
export function contextEditItems(
  record: ContextEditRecord,
  precedingItems: readonly TranscriptItem[],
  earlierFoldRecords: readonly ContextEditRecord[],
): TranscriptItem[] | undefined
```

The record's `context_folded` / `context_pruned` items; `undefined` when it does not resolve.
`precedingItems`: the session's transcript items before the record, oldest first.
`earlierFoldRecords`: the session's completed fold records before it, oldest first.

<a id="interface-isFoldRecord"></a>

**`isFoldRecord`** · `packages/harness-bridge/src/t3/contextEdits.ts:93-95` · function · ×1 files · ×1 uses

```ts
export function isFoldRecord(toolName: string | null): boolean
```

Whether the record is a fold record, which later fold records read (`earlierFoldRecords`).

<a id="interface-CAPABILITIES"></a>

**`CAPABILITIES`** · `packages/harness-bridge/src/t3/contextEdits.ts:37` · constant · ×0 files · ×0 uses

```ts
export const CAPABILITIES: ReadonlySet<Capability>
```

<a id="interface-CHARACTERS_PER_TOKEN"></a>

**`CHARACTERS_PER_TOKEN`** · `packages/harness-bridge/src/t3/contextEdits.ts:35` · constant · ×0 files · ×0 uses

```ts
export const CHARACTERS_PER_TOKEN
```

Rule of thumb converting characters to estimated tokens; here, not in `contextBreakdown.ts`, to keep the modules acyclic.

<a id="interface-FoldSpan"></a>

**`FoldSpan`** · `packages/harness-bridge/src/t3/contextEdits.ts:58` · type · ×0 files · ×0 uses

```ts
export type FoldSpan
```

One fold of a fold record: Pi's turn numbers and, where recorded, the times (ms) of their user messages.

<a id="interface-UNPROVEN_CAPABILITIES_BY_HARNESS"></a>

**`UNPROVEN_CAPABILITIES_BY_HARNESS`** · `packages/harness-bridge/src/t3/contextEdits.ts:40-43` · constant · ×0 files · ×0 uses

```ts
export const UNPROVEN_CAPABILITIES_BY_HARNESS: UnprovenCapabilitiesByHarness
```

Only Pi has pi-context-prune.

<a id="interface-resolveFoldRange"></a>

**`resolveFoldRange`** · `packages/harness-bridge/src/t3/contextEdits.ts:224-248` · function · ×0 files · ×0 uses

```ts
export function resolveFoldRange(
  fold: FoldSpan,
  precedingItems: readonly TranscriptItem[],
  recordItemId: string,
): FoldRange | undefined
```

The transcript item ids a fold spans, counted by user items; `undefined` when the turns are not among them or a
fold time does not fall into its counted turn.
