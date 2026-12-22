# `ts/log`

Append-only JSON-lines log primitive with typed items, schemas, optional kept fold and a generated agent tool.

Provides the log primitive: a `.jsonl` file of actions on items of one record type, from which state is replayed and rendered through a schema. A role bundles logs into one generated agent tool. Writes are made safe with a pid lock plus an in-process queue, and an optional fold keeps derived state in a side file that is rebuilt when stale. The index file is the single surface the library entry imports from.

## Boundaries

- Consumed by other ts/ code through index.ts
- Does not depend on the memory store

## Parent

- [`ts/`](../ts.md)

## Contents

| Name                              | Description |
| --------------------------------- | --- |
| [`index.ts`](log/index.ts.md)     | Log surface: re-exports everything of the records module. |
| [`records.ts`](log/records.ts.md) | The log primitive: append-only JSON-lines logs of typed items with schemas, optional kept fold, and an agent tool. |

## Imports from

- [`ts/`](../ts.md)

## Imported by

- [`ts/`](../ts.md)
- [`ts/user_memory/`](user_memory.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Action`](log/records.ts.md#interface-Action) | type | ×1 | ×2 |  | `ts/log/records.ts:141` |
| [`Change`](log/records.ts.md#interface-Change) | type | ×1 | ×1 | One change `appendWith`'s decide asks for. | `ts/log/records.ts:607-612` |
| [`Log`](log/records.ts.md#interface-Log) | class | ×1 | ×2 |  | `ts/log/records.ts:275-604` |
| [`record`](log/records.ts.md#interface-record) | function | ×1 | ×1 |  | `ts/log/records.ts:116-131` |
| [`text`](log/records.ts.md#interface-text) | constant | ×1 | ×1 |  | `ts/log/records.ts:72` |

**`Action`** · `ts/log/records.ts:141` · type · ×1 files · ×2 uses

```ts
export type Action
```

**`Change`** · `ts/log/records.ts:607-612` · type · ×1 files · ×1 uses

```ts
export type Change<F extends Fields = Fields>
```

One change `appendWith`'s decide asks for.

**`Log`** · `ts/log/records.ts:275-604` · class · ×1 files · ×2 uses

```ts
export class Log<F extends Fields = Fields, S = unknown>
```

**`record`** · `ts/log/records.ts:116-131` · function · ×1 files · ×1 uses

```ts
export function record<F extends Fields>(name: string, definition: { describe: string; fields: F }): RecordType<F>
```

**`text`** · `ts/log/records.ts:72` · constant · ×1 files · ×1 uses

```ts
export const text
```
