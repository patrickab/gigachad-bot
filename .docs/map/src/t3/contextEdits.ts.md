# `src/t3/contextEdits.ts`

Context folds and prunes on the t3 fork (capabilities `contextFold`, `contextPrune`): Pi's fold and prune records as…

## Directory

- [`src/t3/`](../t3.md)

## Imports

- [`src/t3/turnControl.ts`](turnControl.ts.md)

## Imported by

- [`src/t3/contextBreakdown.ts`](contextBreakdown.ts.md)
- [`src/t3/engine.ts`](engine.ts.md)
- [`src/t3/events.ts`](events.ts.md)
- [`src/t3/transcript.ts`](transcript.ts.md)
- [`src/t3/transcriptItems.ts`](transcriptItems.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ContextEditRecord`](#interface-ContextEditRecord) | type | ×2 | ×5 | A fold or prune record as the fork stores it: the custom message's content and details. | `src/t3/contextEdits.ts:50-55` |
| [`isContextEditRecord`](#interface-isContextEditRecord) | function | ×2 | ×3 |  | `src/t3/contextEdits.ts:88-90` |
| [`CHARACTERS_PER_TOKEN`](#interface-CHARACTERS_PER_TOKEN) | constant | ×1 | ×1 | Rule of thumb converting characters to estimated tokens; here, not in `contextBreakdown.ts`, to keep the modules… | `src/t3/contextEdits.ts:35` |
| [`contextEditItems`](#interface-contextEditItems) | function | ×1 | ×1 | The record's `context_folded` / `context_pruned` items; `undefined` when it does not resolve. `precedingItems`: the… | `src/t3/contextEdits.ts:102-116` |
| [`isFoldRecord`](#interface-isFoldRecord) | function | ×1 | ×1 | Whether the record is a fold record, which later fold records read (`earlierFoldRecords`). | `src/t3/contextEdits.ts:93-95` |
| [`CAPABILITIES`](#interface-CAPABILITIES) | constant | ×0 | ×0 |  | `src/t3/contextEdits.ts:37` |
| [`FoldSpan`](#interface-FoldSpan) | type | ×0 | ×0 | One fold of a fold record: Pi's turn numbers and, where recorded, the times (ms) of their user messages. | `src/t3/contextEdits.ts:58` |
| [`UNPROVEN_CAPABILITIES_BY_HARNESS`](#interface-UNPROVEN_CAPABILITIES_BY_HARNESS) | constant | ×0 | ×0 | Only Pi has pi-context-prune. | `src/t3/contextEdits.ts:40-43` |
| [`resolveFoldRange`](#interface-resolveFoldRange) | function | ×0 | ×0 | The transcript item ids a fold spans, counted by user items; `undefined` when the turns are not among them or a fold… | `src/t3/contextEdits.ts:224-248` |

<a id="interface-ContextEditRecord"></a>

**`ContextEditRecord`** · `src/t3/contextEdits.ts:50-55` · type · ×2 files · ×5 uses

```ts
export type ContextEditRecord
```

A fold or prune record as the fork stores it: the custom message's content and details.

<a id="interface-isContextEditRecord"></a>

**`isContextEditRecord`** · `src/t3/contextEdits.ts:88-90` · function · ×2 files · ×3 uses

```ts
export function isContextEditRecord(toolName: string | null): boolean
```

<a id="interface-CHARACTERS_PER_TOKEN"></a>

**`CHARACTERS_PER_TOKEN`** · `src/t3/contextEdits.ts:35` · constant · ×1 files · ×1 uses

```ts
export const CHARACTERS_PER_TOKEN
```

Rule of thumb converting characters to estimated tokens; here, not in `contextBreakdown.ts`, to keep the modules acyclic.

<a id="interface-contextEditItems"></a>

**`contextEditItems`** · `src/t3/contextEdits.ts:102-116` · function · ×1 files · ×1 uses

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

**`isFoldRecord`** · `src/t3/contextEdits.ts:93-95` · function · ×1 files · ×1 uses

```ts
export function isFoldRecord(toolName: string | null): boolean
```

Whether the record is a fold record, which later fold records read (`earlierFoldRecords`).

<a id="interface-CAPABILITIES"></a>

**`CAPABILITIES`** · `src/t3/contextEdits.ts:37` · constant · ×0 files · ×0 uses

```ts
export const CAPABILITIES: ReadonlySet<Capability>
```

<a id="interface-FoldSpan"></a>

**`FoldSpan`** · `src/t3/contextEdits.ts:58` · type · ×0 files · ×0 uses

```ts
export type FoldSpan
```

One fold of a fold record: Pi's turn numbers and, where recorded, the times (ms) of their user messages.

<a id="interface-UNPROVEN_CAPABILITIES_BY_HARNESS"></a>

**`UNPROVEN_CAPABILITIES_BY_HARNESS`** · `src/t3/contextEdits.ts:40-43` · constant · ×0 files · ×0 uses

```ts
export const UNPROVEN_CAPABILITIES_BY_HARNESS: UnprovenCapabilitiesByHarness
```

Only Pi has pi-context-prune.

<a id="interface-resolveFoldRange"></a>

**`resolveFoldRange`** · `src/t3/contextEdits.ts:224-248` · function · ×0 files · ×0 uses

```ts
export function resolveFoldRange(
  fold: FoldSpan,
  precedingItems: readonly TranscriptItem[],
  recordItemId: string,
): FoldRange | undefined
```

The transcript item ids a fold spans, counted by user items; `undefined` when the turns are not among them or a
fold time does not fall into its counted turn.
