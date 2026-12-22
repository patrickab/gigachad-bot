# `packages/harness-bridge/src/t3/transcriptItems.ts`

Pure mapping of one fork turn item to the contract's transcript items. Used by `transcript.ts` for stored items and…

## Directory

- [`packages/harness-bridge/src/t3/`](../t3.md)

## Imports

- [`packages/harness-bridge/src/t3/claudeToolHooks.ts`](claudeToolHooks.ts.md)
- [`packages/harness-bridge/src/t3/contextEdits.ts`](contextEdits.ts.md)
- [`packages/harness-bridge/src/t3/injectedContext.ts`](injectedContext.ts.md)
- [`packages/harness-bridge/src/t3/mapping.ts`](mapping.ts.md)
- [`packages/harness-bridge/src/t3/piToolHooks.ts`](piToolHooks.ts.md)

## Imported by

- [`packages/harness-bridge/src/t3/claudeToolHooks.ts`](claudeToolHooks.ts.md)
- [`packages/harness-bridge/src/t3/dialogs.ts`](dialogs.ts.md)
- [`packages/harness-bridge/src/t3/events.ts`](events.ts.md)
- [`packages/harness-bridge/src/t3/pendingMessages.ts`](pendingMessages.ts.md)
- [`packages/harness-bridge/src/t3/piToolHooks.ts`](piToolHooks.ts.md)
- [`packages/harness-bridge/src/t3/runHooks.ts`](runHooks.ts.md)
- [`packages/harness-bridge/src/t3/threadRuns.ts`](threadRuns.ts.md)
- [`packages/harness-bridge/src/t3/transcript.ts`](transcript.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`T3TurnItem`](#interface-T3TurnItem) | type | ×8 | ×42 | The fields every fork turn item has, as far as the mapping reads them. | `packages/harness-bridge/src/t3/transcriptItems.ts:54-64` |
| [`toTranscriptItems`](#interface-toTranscriptItems) | function | ×3 | ×3 | The contract's items for one fork turn item, in transcript order; `harness` is the session's. `precedingItems` /… | `packages/harness-bridge/src/t3/transcriptItems.ts:111-144` |
| [`completedContextEditRecordOf`](#interface-completedContextEditRecordOf) | function | ×1 | ×1 | A completed fold or prune record as `contextEdits.ts` reads it; `undefined` for any other item. | `packages/harness-bridge/src/t3/transcriptItems.ts:159-170` |
| [`TOOL_RESULT_ID_SUFFIX`](#interface-TOOL_RESULT_ID_SUFFIX) | constant | ×0 | ×0 |  | `packages/harness-bridge/src/t3/transcriptItems.ts:36` |

<a id="interface-T3TurnItem"></a>

**`T3TurnItem`** · `packages/harness-bridge/src/t3/transcriptItems.ts:54-64` · type · ×8 files · ×42 uses

```ts
export type T3TurnItem
```

The fields every fork turn item has, as far as the mapping reads them.

<a id="interface-toTranscriptItems"></a>

**`toTranscriptItems`** · `packages/harness-bridge/src/t3/transcriptItems.ts:111-144` · function · ×3 files · ×3 uses

```ts
export function toTranscriptItems(
  item: T3TurnItem,
  harness: HarnessId,
  precedingItems: readonly TranscriptItem[],
  earlierFoldRecords: readonly ContextEditRecord[],
): TranscriptItem[]
```

The contract's items for one fork turn item, in transcript order; `harness` is the session's.
`precedingItems` / `earlierFoldRecords`: the session's transcript items and completed fold records
(`completedContextEditRecordOf`) before this one, oldest first; read only by fold and prune records.

<a id="interface-completedContextEditRecordOf"></a>

**`completedContextEditRecordOf`** · `packages/harness-bridge/src/t3/transcriptItems.ts:159-170` · function · ×1 files · ×1 uses

```ts
export function completedContextEditRecordOf(item: T3TurnItem): ContextEditRecord | undefined
```

A completed fold or prune record as `contextEdits.ts` reads it; `undefined` for any other item.

<a id="interface-TOOL_RESULT_ID_SUFFIX"></a>

**`TOOL_RESULT_ID_SUFFIX`** · `packages/harness-bridge/src/t3/transcriptItems.ts:36` · constant · ×0 files · ×0 uses

```ts
export const TOOL_RESULT_ID_SUFFIX
```
