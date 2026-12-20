# `pi-host/src/catalog/entries.ts`

Serves a Pi session file's entries for previews and factory timelines, cached per file version.

Consumes:
- Host.readEntries and Host.sessionMeta
- pathToRoot and isPrompt from host/entries.ts

Provides:
- sessionEntries with cuts: turns tail, or customType+since timeline
- assistantAnswer: text, model, stopReason, usage of an assistant message

Facts:
- Reads Pi JSONL as Pi writes it: message entries with role user/assistant/toolResult, custom entries with customType; no OMP-specific handling

## Directory

- [`pi-host/src/catalog/`](../catalog.md)

## Imports

- [`pi-host/src/host/entries.ts`](../host/entries.ts.md)
- [`pi-host/src/host/index.ts`](../host/index.ts.md)
- [`pi-host/src/media.ts`](../media.ts.md)

## Imported by

- [`pi-host/src/catalog/index.ts`](index.ts.md)
- [`pi-host/src/supervisor/host.ts`](../supervisor/host.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`forgetEntries`](#interface-forgetEntries) | function | ×1 | ×1 | Drop a session file's cached answers (a rewrite must not leave removed entries in memory). | `pi-host/src/catalog/entries.ts:25-27` |
| [`sessionEntries`](#interface-sessionEntries) | function | ×1 | ×1 | The entries of the session file at `sessionPath` cut as `query` says, cached per file version and query. Undefined when… | `pi-host/src/catalog/entries.ts:102-116` |
| [`EntriesQuery`](#interface-EntriesQuery) | type | ×0 | ×0 | Which cut of the file to answer: `turns` excludes the other three. | `pi-host/src/catalog/entries.ts:18` |
| [`assistantAnswer`](#interface-assistantAnswer) | function | ×0 | ×0 | An assistant message entry cut to what a timeline shows: `type: "message"`, its id and timestamp, and a message of… | `pi-host/src/catalog/entries.ts:55-78` |
| [`branchTail`](#interface-branchTail) | function | ×0 | ×0 | The active branch of `entries` (root to `leafId`) from its `turns`-th last prompt on, tool result images left out. | `pi-host/src/catalog/entries.ts:43-48` |
| [`entriesAfter`](#interface-entriesAfter) | function | ×0 | ×0 | The entries appended after the entry `since` (all when undefined), only the `custom` ones whose `customType` starts… | `pi-host/src/catalog/entries.ts:85-96` |

<a id="interface-forgetEntries"></a>

**`forgetEntries`** · `pi-host/src/catalog/entries.ts:25-27` · function · ×1 files · ×1 uses

```ts
export function forgetEntries(sessionPath: string): void
```

Drop a session file's cached answers (a rewrite must not leave removed entries in memory).

<a id="interface-sessionEntries"></a>

**`sessionEntries`** · `pi-host/src/catalog/entries.ts:102-116` · function · ×1 files · ×1 uses

```ts
export async function sessionEntries(host: Host, sessionPath: string, query: EntriesQuery = {}): Promise<SessionEntries | undefined>
```

The entries of the session file at `sessionPath` cut as `query` says, cached per file version and query. Undefined
when `query.since` names no entry of the file.

<a id="interface-EntriesQuery"></a>

**`EntriesQuery`** · `pi-host/src/catalog/entries.ts:18` · type · ×0 files · ×0 uses

```ts
export type EntriesQuery
```

Which cut of the file to answer: `turns` excludes the other three.

<a id="interface-assistantAnswer"></a>

**`assistantAnswer`** · `pi-host/src/catalog/entries.ts:55-78` · function · ×0 files · ×0 uses

```ts
export function assistantAnswer(entry: Entry): Entry | undefined
```

An assistant message entry cut to what a timeline shows: `type: "message"`, its id and timestamp, and a message of
`role`, the joined `text` blocks, `model`, `stopReason` and `usage` (input with cache reads and writes, output,
`cost` in dollars). Undefined for any other entry.

<a id="interface-branchTail"></a>

**`branchTail`** · `pi-host/src/catalog/entries.ts:43-48` · function · ×0 files · ×0 uses

```ts
export function branchTail({ entries, leafId }: SessionEntries, turns: number): SessionEntries
```

The active branch of `entries` (root to `leafId`) from its `turns`-th last prompt on, tool result images left out.

The first kept entry's parent is left out, so a reader walking parents from the leaf stops there.

<a id="interface-entriesAfter"></a>

**`entriesAfter`** · `pi-host/src/catalog/entries.ts:85-96` · function · ×0 files · ×0 uses

```ts
export function entriesAfter({ entries, leafId }: SessionEntries, customType?: string, since?: string, assistant = false): SessionEntries | undefined
```

The entries appended after the entry `since` (all when undefined), only the `custom` ones whose `customType` starts
with `customType` when given, and with `assistant` the assistant answers among them (`assistantAnswer`). `leafId`
stays the file's last entry, the `since` of the next read. Undefined when no entry has the id `since`.
