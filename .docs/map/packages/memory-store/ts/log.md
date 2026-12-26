# `packages/memory-store/ts/log`

Append-only logs for data several agents edit: keeps who changed what and why, and replays the current state.

It serves shared data such as a plan's brainstorm, where the history of changes matters as much as the current content. A consumer describes the fields of a record and, where agents are to work on the log directly, what each audience may see and do; from that description one tool for listing and changing the records can be generated too.

A change is decided under a file lock and appended to the log file as a line; a purge, which erases an item, rewrites the file instead. A batch is checked whole before any of it is written, so one invalid change refuses all of it. An edit names the last change its author saw and is refused when the item changed since; an edit inside a batch names none, so the code that decides the batch has to detect conflicts itself. Readers replay the file into current items; a computed state cached beside it can always be deleted and rebuilt. An unfinished last line is ignored and cut off by the next append, while a damaged complete line fails a read that replays the log, with its file and line number; reading a cached state that is current checks the last line alone.

## Boundaries

- The log file alone is the truth; nothing may treat the cached state beside it as a source

## Parent

- [`packages/memory-store/ts/`](../ts.md)

## Contents

| Name                              | Description |
| --------------------------------- | --- |
| [`index.ts`](log/index.ts.md)     | Entry of the append-only log part of memory-store. |
| [`records.ts`](log/records.ts.md) | Append-only logs of typed records: changes are kept as lines and the current state is replayed from them. |

## Imports from

- [`packages/memory-store/ts/`](../ts.md)

## Imported by

- [`packages/memory-store/ts/`](../ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Log`](log/records.ts.md#interface-Log) | class | ×7 | ×17 |  | `packages/memory-store/ts/log/records.ts:307-652` |
| [`record`](log/records.ts.md#interface-record) | function | ×7 | ×9 |  | `packages/memory-store/ts/log/records.ts:134-150` |
| [`line`](log/records.ts.md#interface-line) | constant | ×6 | ×32 |  | `packages/memory-store/ts/log/records.ts:73` |
| [`Item`](log/records.ts.md#interface-Item) | type | ×5 | ×10 |  | `packages/memory-store/ts/log/records.ts:107` |
| [`text`](log/records.ts.md#interface-text) | constant | ×5 | ×13 |  | `packages/memory-store/ts/log/records.ts:74` |
| [`Action`](log/records.ts.md#interface-Action) | type | ×4 | ×6 |  | `packages/memory-store/ts/log/records.ts:160` |
| [`json`](log/records.ts.md#interface-json) | function | ×4 | ×9 | Any JSON value, stored as itself; `T` is the caller's claim and is not checked. No default: a missing value is refused. | `packages/memory-store/ts/log/records.ts:87` |
| [`Change`](log/records.ts.md#interface-Change) | type | ×3 | ×4 | One change `appendWith`'s decide asks for. | `packages/memory-store/ts/log/records.ts:655-660` |
| [`Field`](log/records.ts.md#interface-Field) | type | ×3 | ×6 |  | `packages/memory-store/ts/log/records.ts:37-48` |
| [`lines`](log/records.ts.md#interface-lines) | constant | ×2 | ×6 | A list of one-line strings. | `packages/memory-store/ts/log/records.ts:77-78` |
| [`LogView`](log/records.ts.md#interface-LogView) | type | ×1 | ×1 | The log as `appendWith`'s decide sees it under the lock. | `packages/memory-store/ts/log/records.ts:663-670` |
| [`RecordTool`](log/records.ts.md#interface-RecordTool) | type | ×1 | ×1 |  | `packages/memory-store/ts/log/records.ts:284-290` |
| [`RecordType`](log/records.ts.md#interface-RecordType) | type | ×1 | ×1 |  | `packages/memory-store/ts/log/records.ts:109-117` |
| [`RecordWrite`](log/records.ts.md#interface-RecordWrite) | type | ×1 | ×1 | An add or edit as a record's `validate` sees it; it is an edit when `items` holds `id`. | `packages/memory-store/ts/log/records.ts:121-130` |
| [`Role`](log/records.ts.md#interface-Role) | class | ×1 | ×1 |  | `packages/memory-store/ts/log/records.ts:752-818` |
| [`choice`](log/records.ts.md#interface-choice) | function | ×1 | ×6 |  | `packages/memory-store/ts/log/records.ts:81-84` |
| [`schema`](log/records.ts.md#interface-schema) | function | ×1 | ×2 | What one audience sees and may edit. The owning record is known once a Log binds the schema. | `packages/memory-store/ts/log/records.ts:207-273` |

**`Log`** · `packages/memory-store/ts/log/records.ts:307-652` · class · ×7 files · ×17 uses

```ts
export class Log<F extends Fields = Fields, S = unknown>
```

**`record`** · `packages/memory-store/ts/log/records.ts:134-150` · function · ×7 files · ×9 uses

```ts
export function record<F extends Fields>(name: string, definition: RecordDefinition<F>): RecordType<F>
```

**`line`** · `packages/memory-store/ts/log/records.ts:73` · constant · ×6 files · ×32 uses

```ts
export const line
```

**`Item`** · `packages/memory-store/ts/log/records.ts:107` · type · ×5 files · ×10 uses

```ts
export type Item<F extends Fields = Fields>
```

**`text`** · `packages/memory-store/ts/log/records.ts:74` · constant · ×5 files · ×13 uses

```ts
export const text
```

**`Action`** · `packages/memory-store/ts/log/records.ts:160` · type · ×4 files · ×6 uses

```ts
export type Action
```

**`json`** · `packages/memory-store/ts/log/records.ts:87` · function · ×4 files · ×9 uses

```ts
export function json<T = unknown>(options: FieldOptions & { nullable: true }): Field<T | null>
```

Any JSON value, stored as itself; `T` is the caller's claim and is not checked. No default: a missing value is refused.

**`Change`** · `packages/memory-store/ts/log/records.ts:655-660` · type · ×3 files · ×4 uses

```ts
export type Change<F extends Fields = Fields>
```

One change `appendWith`'s decide asks for.

**`Field`** · `packages/memory-store/ts/log/records.ts:37-48` · type · ×3 files · ×6 uses

```ts
export type Field<Value = unknown>
```

**`lines`** · `packages/memory-store/ts/log/records.ts:77-78` · constant · ×2 files · ×6 uses

```ts
export const lines
```

A list of one-line strings.

**`LogView`** · `packages/memory-store/ts/log/records.ts:663-670` · type · ×1 files · ×1 uses

```ts
export type LogView<F extends Fields = Fields, S = unknown>
```

The log as `appendWith`'s decide sees it under the lock.

**`RecordTool`** · `packages/memory-store/ts/log/records.ts:284-290` · type · ×1 files · ×1 uses

```ts
export type RecordTool
```

**`RecordType`** · `packages/memory-store/ts/log/records.ts:109-117` · type · ×1 files · ×1 uses

```ts
export type RecordType<F extends Fields = Fields>
```

**`RecordWrite`** · `packages/memory-store/ts/log/records.ts:121-130` · type · ×1 files · ×1 uses

```ts
export type RecordWrite<F extends Fields = Fields>
```

An add or edit as a record's `validate` sees it; it is an edit when `items` holds `id`.

**`Role`** · `packages/memory-store/ts/log/records.ts:752-818` · class · ×1 files · ×1 uses

```ts
export class Role
```

**`choice`** · `packages/memory-store/ts/log/records.ts:81-84` · function · ×1 files · ×6 uses

```ts
export function choice<const Options extends readonly string[], O extends FieldOptions = {}>(options: Options, fieldOptions = {} as O): Field<Typed<Options[number], O>>
```

**`schema`** · `packages/memory-store/ts/log/records.ts:207-273` · function · ×1 files · ×2 uses

```ts
export function schema(options: SchemaOptions): BoundSchema
```

What one audience sees and may edit. The owning record is known once a Log binds the schema.
