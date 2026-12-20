# `src/t3/transcriptItems.ts`

Pure mapping of one fork turn item to the contract's transcript items, for stored items and streamed ones.

Maps by the fork item's `type`. Tool-like items (dynamic_tool, command_execution, file_change) become a tool_call plus, once ended, a tool_result; text kinds become user/assistant/reasoning; a subagent with a child thread becomes a subagent item; a system_notice becomes a notice item; Pi's fold and prune records become context_folded / context_pruned items through contextEdits.ts; a gated Pi session's tool approval request maps to nothing; every other kind passes through as a `native` item carrying the whole fork item.

Consumes:
- Fork turn item JSON as stored and as streamed in turn-item.updated (type, status, title, nativeItemRef, startedAt, updatedAt, kind-specific fields)
- encodeTurnId and withoutContextReferences from mapping.ts
- contextEditItems / isContextEditRecord / ContextEditRecord from contextEdits.ts
- isPiToolApprovalItem from piToolHooks.ts

Provides:
- toTranscriptItems(item, harness, precedingItems, earlierFoldRecords): the session's mapped items and completed fold records before this one (required), read only by fold and prune records
- completedContextEditRecordOf(item): a completed fold or prune record as contextEdits.ts reads it, used by transcript.ts to collect earlier fold records
- T3TurnItem type
- TOOL_RESULT_ID_SUFFIX

Invariants:
- system_notice (every harness) becomes a `notice` item: origin harness, no action, text = message, level warning/error kept, anything else or absent = info
- A running pi.custom/context-fold or context-prune-summary record maps to no item; an ended one maps to context items, or to tool_call + tool_result when it is not completed or does not resolve
- Other unmodelled fork item types (compaction, checkpoint, ...) are never dropped: they become `native` with kind = the fork type and data = the item; the only dropped kind is a Pi tool approval request (piToolHooks.ts)
- A dynamic_tool's name is toolName, else title, else the type; its output is read as text (content blocks, {error}, or JSON.stringify of anything else)
- A file_change result's output is empty, except a failed one with diffStr: then diffStr, where the fork puts Pi's error text (e.g. a blocking hook's reason) when the tool made no patch
- isError of a tool_result is status !== completed
- An item with runId null gets an empty run id in its encoded turn id

Facts:
- Other Pi extension output (pi.widget/<key>, pi.entry/<customType>, other pi.custom/<type>) arrives as dynamic_tool and reads as an ordinary tool_call/tool_result named after the reserved toolName prefix

## Directory

- [`src/t3/`](../t3.md)

## Imports

- [`src/t3/contextEdits.ts`](contextEdits.ts.md)
- [`src/t3/mapping.ts`](mapping.ts.md)

## Imported by

- [`src/t3/dialogs.ts`](dialogs.ts.md)
- [`src/t3/events.ts`](events.ts.md)
- [`src/t3/pendingMessages.ts`](pendingMessages.ts.md)
- [`src/t3/threadRuns.ts`](threadRuns.ts.md)
- [`src/t3/transcript.ts`](transcript.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`T3TurnItem`](#interface-T3TurnItem) | type | ×5 | ×25 | The fields every fork turn item has, as far as the mapping reads them. | `src/t3/transcriptItems.ts:44-54` |
| [`toTranscriptItems`](#interface-toTranscriptItems) | function | ×2 | ×2 | The contract's items for one fork turn item, in transcript order; `harness` is the session's. `precedingItems` /… | `src/t3/transcriptItems.ts:101-131` |
| [`completedContextEditRecordOf`](#interface-completedContextEditRecordOf) | function | ×1 | ×1 | A completed fold or prune record as `contextEdits.ts` reads it; `undefined` for any other item. | `src/t3/transcriptItems.ts:146-157` |
| [`TOOL_RESULT_ID_SUFFIX`](#interface-TOOL_RESULT_ID_SUFFIX) | constant | ×0 | ×0 |  | `src/t3/transcriptItems.ts:26` |

<a id="interface-T3TurnItem"></a>

**`T3TurnItem`** · `src/t3/transcriptItems.ts:44-54` · type · ×5 files · ×25 uses

```ts
export type T3TurnItem
```

The fields every fork turn item has, as far as the mapping reads them.

<a id="interface-toTranscriptItems"></a>

**`toTranscriptItems`** · `src/t3/transcriptItems.ts:101-131` · function · ×2 files · ×2 uses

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

**`completedContextEditRecordOf`** · `src/t3/transcriptItems.ts:146-157` · function · ×1 files · ×1 uses

```ts
export function completedContextEditRecordOf(item: T3TurnItem): ContextEditRecord | undefined
```

A completed fold or prune record as `contextEdits.ts` reads it; `undefined` for any other item.

<a id="interface-TOOL_RESULT_ID_SUFFIX"></a>

**`TOOL_RESULT_ID_SUFFIX`** · `src/t3/transcriptItems.ts:26` · constant · ×0 files · ×0 uses

```ts
export const TOOL_RESULT_ID_SUFFIX
```
