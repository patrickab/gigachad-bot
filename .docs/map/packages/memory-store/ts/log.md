# `packages/memory-store/ts/log`

Append-only logs for data several agents edit: keeps who changed what and why, and replays the current state.

It serves shared data such as a plan's brainstorm, where the history of changes matters as much as the current content. A consumer describes the fields of a record and what each audience may see and do; from that description the one tool agents use to list and change the records is generated too.

A change is decided under a file lock and appended to the log file as a line, a batch either whole or not at all. An edit names the last change its author saw and is refused when the item changed since. Readers replay the file into current items; a computed state cached beside it can always be deleted and rebuilt. An unfinished last line is ignored and cut off by the next append, while a damaged complete line fails the read with its file and line number.

## Boundaries

- The log file alone is the truth; nothing may treat the cached state beside it as a source

## Parent

- [`packages/memory-store/ts/`](../ts.md)

## Contents

| Name                              | Description |
| --------------------------------- | --- |
| [`index.ts`](log/index.ts.md)     | Entry of the append-only log part of memory-store. |
| [`records.ts`](log/records.ts.md) | Append-only logs of typed records: every change is kept as a line and the current state is replayed from it. |

## Imports from

- [`packages/memory-store/ts/`](../ts.md)

## Imported by

- [`packages/memory-store/ts/`](../ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Log`](log/records.ts.md#interface-Log) | class | ×5 | ×11 |  | `packages/memory-store/ts/log/records.ts:273-593` |
| [`record`](log/records.ts.md#interface-record) | function | ×4 | ×5 |  | `packages/memory-store/ts/log/records.ts:116-131` |
| [`text`](log/records.ts.md#interface-text) | constant | ×4 | ×6 |  | `packages/memory-store/ts/log/records.ts:72` |
| [`Action`](log/records.ts.md#interface-Action) | type | ×3 | ×5 |  | `packages/memory-store/ts/log/records.ts:141` |
| [`Item`](log/records.ts.md#interface-Item) | type | ×3 | ×5 |  | `packages/memory-store/ts/log/records.ts:105` |
| [`line`](log/records.ts.md#interface-line) | constant | ×3 | ×10 |  | `packages/memory-store/ts/log/records.ts:71` |
| [`Change`](log/records.ts.md#interface-Change) | type | ×1 | ×1 | One change `appendWith`'s decide asks for. | `packages/memory-store/ts/log/records.ts:596-601` |
| [`Field`](log/records.ts.md#interface-Field) | type | ×1 | ×1 |  | `packages/memory-store/ts/log/records.ts:35-46` |
| [`json`](log/records.ts.md#interface-json) | function | ×1 | ×1 | Any JSON value, stored as itself; `T` is the caller's claim and is not checked. No default: a missing value is refused. | `packages/memory-store/ts/log/records.ts:85` |
| [`lines`](log/records.ts.md#interface-lines) | constant | ×1 | ×5 | A list of one-line strings. | `packages/memory-store/ts/log/records.ts:75-76` |

**`Log`** · `packages/memory-store/ts/log/records.ts:273-593` · class · ×5 files · ×11 uses

```ts
export class Log<F extends Fields = Fields, S = unknown>
```

**`record`** · `packages/memory-store/ts/log/records.ts:116-131` · function · ×4 files · ×5 uses

```ts
export function record<F extends Fields>(name: string, definition: { describe: string; fields: F }): RecordType<F>
```

**`text`** · `packages/memory-store/ts/log/records.ts:72` · constant · ×4 files · ×6 uses

```ts
export const text
```

**`Action`** · `packages/memory-store/ts/log/records.ts:141` · type · ×3 files · ×5 uses

```ts
export type Action
```

**`Item`** · `packages/memory-store/ts/log/records.ts:105` · type · ×3 files · ×5 uses

```ts
export type Item<F extends Fields = Fields>
```

**`line`** · `packages/memory-store/ts/log/records.ts:71` · constant · ×3 files · ×10 uses

```ts
export const line
```

**`Change`** · `packages/memory-store/ts/log/records.ts:596-601` · type · ×1 files · ×1 uses

```ts
export type Change<F extends Fields = Fields>
```

One change `appendWith`'s decide asks for.

**`Field`** · `packages/memory-store/ts/log/records.ts:35-46` · type · ×1 files · ×1 uses

```ts
export type Field<Value = unknown>
```

**`json`** · `packages/memory-store/ts/log/records.ts:85` · function · ×1 files · ×1 uses

```ts
export function json<T = unknown>(options: FieldOptions & { nullable: true }): Field<T | null>
```

Any JSON value, stored as itself; `T` is the caller's claim and is not checked. No default: a missing value is refused.

**`lines`** · `packages/memory-store/ts/log/records.ts:75-76` · constant · ×1 files · ×5 uses

```ts
export const lines
```

A list of one-line strings.
