# `src/frontend/features/mobile/thread/transcriptRows.ts`

Turns a transcript's items into the phone's rows: a run of tool calls and thoughts becomes one row of steps. Items the…

## Directory

- [`src/frontend/features/mobile/thread/`](../thread.md)

## Imports

- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../../lib/domain/threads.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/mobile/thread/TranscriptList.tsx`](TranscriptList.tsx.md)
- [`src/frontend/features/mobile/thread/transcriptParts.tsx`](transcriptParts.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`StepItem`](#interface-StepItem) | type | ×1 | ×1 |  | `src/frontend/features/mobile/thread/transcriptRows.ts:7` |
| [`harnessText`](#interface-harnessText) | function | ×1 | ×1 | The text of a displayed Pi `custom/*` message, "" for every other harness record. | `src/frontend/features/mobile/thread/transcriptRows.ts:15-17` |
| [`transcriptRows`](#interface-transcriptRows) | function | ×1 | ×1 |  | `src/frontend/features/mobile/thread/transcriptRows.ts:24-37` |
| [`TranscriptRow`](#interface-TranscriptRow) | type | ×0 | ×0 |  | `src/frontend/features/mobile/thread/transcriptRows.ts:10-12` |

<a id="interface-StepItem"></a>

**`StepItem`** · `src/frontend/features/mobile/thread/transcriptRows.ts:7` · type · ×1 files · ×1 uses

```ts
export type StepItem
```

<a id="interface-harnessText"></a>

**`harnessText`** · `src/frontend/features/mobile/thread/transcriptRows.ts:15-17` · function · ×1 files · ×1 uses

```ts
export function harnessText({ type, payload }: HarnessItem): string
```

The text of a displayed Pi `custom/*` message, "" for every other harness record.

<a id="interface-transcriptRows"></a>

**`transcriptRows`** · `src/frontend/features/mobile/thread/transcriptRows.ts:24-37` · function · ×1 files · ×1 uses

```ts
export function transcriptRows(items: readonly ThreadItem[]): TranscriptRow[]
```

<a id="interface-TranscriptRow"></a>

**`TranscriptRow`** · `src/frontend/features/mobile/thread/transcriptRows.ts:10-12` · type · ×0 files · ×0 uses

```ts
export type TranscriptRow
```
