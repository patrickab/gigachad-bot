# `src/t3/transcriptItems.ts`

Pure mapping of one fork turn item to the contract's transcript items. Used by `transcript.ts` for stored items and…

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
