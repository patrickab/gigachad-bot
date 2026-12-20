# `src/t3/transcriptItems.ts`

Pure mapping of one fork turn item to the contract's transcript items, for stored items and streamed ones.

Maps by the fork item's `type`. Tool-like items (dynamic_tool, command_execution, file_change) become a tool_call plus, once ended, a tool_result; text kinds become user/assistant/reasoning; a subagent with a child thread becomes a subagent item; every other kind passes through as a `native` item carrying the whole fork item.

Consumes:
- Fork turn item JSON as stored and as streamed in turn-item.updated (type, status, title, nativeItemRef, startedAt, updatedAt, kind-specific fields)
- encodeTurnId and withoutContextReferences from mapping.ts

Provides:
- toTranscriptItems(item, harness)
- T3TurnItem type
- TOOL_RESULT_ID_SUFFIX

Invariants:
- Unknown or unmodelled fork item types (system_notice, compaction, checkpoint, ...) are never dropped: they become `native` with kind = the fork type and data = the item
- A dynamic_tool's name is toolName, else title, else the type; its output is read as text (content blocks, {error}, or JSON.stringify of anything else)
- isError of a tool_result is status !== completed
- An item with runId null gets an empty run id in its encoded turn id

Facts:
- Pi extension output (pi.widget/<key>, pi.entry/<customType>, pi.custom/<type>) arrives as dynamic_tool and so reads as an ordinary tool_call/tool_result named after the reserved toolName prefix
- Pi notify arrives as system_notice and so reads as a `native` item of kind system_notice

## Directory

- [`src/t3/`](../t3.md)

## Imports

- [`src/t3/mapping.ts`](mapping.ts.md)

## Imported by

- [`src/t3/dialogs.ts`](dialogs.ts.md)
- [`src/t3/events.ts`](events.ts.md)
- [`src/t3/threadRuns.ts`](threadRuns.ts.md)
- [`src/t3/transcript.ts`](transcript.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`T3TurnItem`](#interface-T3TurnItem) | type | ×4 | ×12 | The fields every fork turn item has, as far as the mapping reads them. | `src/t3/transcriptItems.ts:39-49` |
| [`toTranscriptItems`](#interface-toTranscriptItems) | function | ×2 | ×2 | The contract's items for one fork turn item, in transcript order; `harness` is the session's. | `src/t3/transcriptItems.ts:76-98` |
| [`TOOL_RESULT_ID_SUFFIX`](#interface-TOOL_RESULT_ID_SUFFIX) | constant | ×0 | ×0 |  | `src/t3/transcriptItems.ts:21` |

<a id="interface-T3TurnItem"></a>

**`T3TurnItem`** · `src/t3/transcriptItems.ts:39-49` · type · ×4 files · ×12 uses

```ts
export type T3TurnItem
```

The fields every fork turn item has, as far as the mapping reads them.

<a id="interface-toTranscriptItems"></a>

**`toTranscriptItems`** · `src/t3/transcriptItems.ts:76-98` · function · ×2 files · ×2 uses

```ts
export function toTranscriptItems(item: T3TurnItem, harness: HarnessId): TranscriptItem[]
```

The contract's items for one fork turn item, in transcript order; `harness` is the session's.

<a id="interface-TOOL_RESULT_ID_SUFFIX"></a>

**`TOOL_RESULT_ID_SUFFIX`** · `src/t3/transcriptItems.ts:21` · constant · ×0 files · ×0 uses

```ts
export const TOOL_RESULT_ID_SUFFIX
```
