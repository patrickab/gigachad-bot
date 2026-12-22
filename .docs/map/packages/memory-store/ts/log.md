# `packages/memory-store/ts/log`

?

## Parent

- [`packages/memory-store/ts/`](../ts.md)

## Contents

| Name                              | Description |
| --------------------------------- | --- |
| [`index.ts`](log/index.ts.md)     | Log surface: the log primitive (records). |
| [`records.ts`](log/records.ts.md) | Records: the owner's log primitive. A Log is an append-only `.jsonl` file of actions on items of one record; the state… |

## Imports from

- [`packages/memory-store/ts/`](../ts.md)

## Imported by

- [`packages/memory-store/ts/`](../ts.md)
- [`packages/memory-store/ts/user_memory/`](user_memory.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Log`](log/records.ts.md#interface-Log) | class | ×4 | ×9 |  | `packages/memory-store/ts/log/records.ts:275-604` |
| [`Action`](log/records.ts.md#interface-Action) | type | ×3 | ×5 |  | `packages/memory-store/ts/log/records.ts:141` |
| [`Item`](log/records.ts.md#interface-Item) | type | ×3 | ×5 |  | `packages/memory-store/ts/log/records.ts:105` |
| [`record`](log/records.ts.md#interface-record) | function | ×3 | ×4 |  | `packages/memory-store/ts/log/records.ts:116-131` |
| [`text`](log/records.ts.md#interface-text) | constant | ×3 | ×5 |  | `packages/memory-store/ts/log/records.ts:72` |
| [`line`](log/records.ts.md#interface-line) | constant | ×2 | ×7 |  | `packages/memory-store/ts/log/records.ts:71` |
| [`Change`](log/records.ts.md#interface-Change) | type | ×1 | ×1 | One change `appendWith`'s decide asks for. | `packages/memory-store/ts/log/records.ts:607-612` |
| [`Field`](log/records.ts.md#interface-Field) | type | ×1 | ×1 |  | `packages/memory-store/ts/log/records.ts:35-46` |
| [`json`](log/records.ts.md#interface-json) | function | ×1 | ×1 | Any JSON value, stored as itself; `T` is the caller's claim and is not checked. No default: a missing value is refused. | `packages/memory-store/ts/log/records.ts:85` |
| [`lines`](log/records.ts.md#interface-lines) | constant | ×1 | ×5 | A list of one-line strings. | `packages/memory-store/ts/log/records.ts:75-76` |

**`Log`** · `packages/memory-store/ts/log/records.ts:275-604` · class · ×4 files · ×9 uses

```ts
export class Log<F extends Fields = Fields, S = unknown>
```

**`Action`** · `packages/memory-store/ts/log/records.ts:141` · type · ×3 files · ×5 uses

```ts
export type Action
```

**`Item`** · `packages/memory-store/ts/log/records.ts:105` · type · ×3 files · ×5 uses

```ts
export type Item<F extends Fields = Fields>
```

**`record`** · `packages/memory-store/ts/log/records.ts:116-131` · function · ×3 files · ×4 uses

```ts
export function record<F extends Fields>(name: string, definition: { describe: string; fields: F }): RecordType<F>
```

**`text`** · `packages/memory-store/ts/log/records.ts:72` · constant · ×3 files · ×5 uses

```ts
export const text
```

**`line`** · `packages/memory-store/ts/log/records.ts:71` · constant · ×2 files · ×7 uses

```ts
export const line
```

**`Change`** · `packages/memory-store/ts/log/records.ts:607-612` · type · ×1 files · ×1 uses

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
