# `packages/memory-store/ts/log/records.ts`

The append-only log primitive: typed records, Log class with folds, schemas for audiences, and the tool-facing Role.

A Log is a .jsonl file of actions on items of one record type; state is replayed from the file. Plugins (repo-map, user memory) and agent-factory build their stores on it.

Consumes:
- lock.ts withLock
- util.ts jsonLines, ifMissing, writeAtomic, MemoryStoreError

Provides:
- Field constructors (line, text, number, lines, priority, choice, boolean, json), record, Log, schema, Role, StaleEdit
- Item, Action, Change, LogView, Fold, Folded, Op, SchemaOp, RecordTool, RecordType types

Invariants:
- Appends run under the log's lock file, queued behind this process's other holders

Facts:
- Private LOCAL_QUEUES queue is one of three copies of the same per-process queue around withLock
- RecordTool and SchemaOp types have no importer outside this file; Role, schema, Schema, StaleEdit, Fold, Action are imported by agent-factory

## Directory

- [`packages/memory-store/ts/log/`](../log.md)

## Imports

- [`packages/memory-store/ts/lock.ts`](../lock.ts.md)
- [`packages/memory-store/ts/util.ts`](../util.ts.md)

## Imported by

- [`packages/memory-store/ts/log/index.ts`](index.ts.md)
- [`packages/memory-store/ts/user_memory/edit.ts`](../user_memory/edit.ts.md)
- [`packages/memory-store/ts/user_memory/topics.ts`](../user_memory/topics.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Log`](#interface-Log) | class | ×4 | ×9 |  | `packages/memory-store/ts/log/records.ts:275-604` |
| [`Action`](#interface-Action) | type | ×3 | ×5 |  | `packages/memory-store/ts/log/records.ts:141` |
| [`Item`](#interface-Item) | type | ×3 | ×5 |  | `packages/memory-store/ts/log/records.ts:105` |
| [`record`](#interface-record) | function | ×3 | ×4 |  | `packages/memory-store/ts/log/records.ts:116-131` |
| [`text`](#interface-text) | constant | ×3 | ×5 |  | `packages/memory-store/ts/log/records.ts:72` |
| [`line`](#interface-line) | constant | ×2 | ×7 |  | `packages/memory-store/ts/log/records.ts:71` |
| [`Change`](#interface-Change) | type | ×1 | ×1 | One change `appendWith`'s decide asks for. | `packages/memory-store/ts/log/records.ts:607-612` |
| [`Field`](#interface-Field) | type | ×1 | ×1 |  | `packages/memory-store/ts/log/records.ts:35-46` |
| [`json`](#interface-json) | function | ×1 | ×1 | Any JSON value, stored as itself; `T` is the caller's claim and is not checked. No default: a missing value is refused. | `packages/memory-store/ts/log/records.ts:85` |
| [`lines`](#interface-lines) | constant | ×1 | ×5 | A list of one-line strings. | `packages/memory-store/ts/log/records.ts:75-76` |
| [`Fold`](#interface-Fold) | type | ×0 | ×0 | A consumer's reduction of a log's actions into one state, kept in `&lt;base>.fold` beside the log. | `packages/memory-store/ts/log/records.ts:144-150` |
| [`Folded`](#interface-Folded) | type | ×0 | ×0 |  | `packages/memory-store/ts/log/records.ts:151` |
| [`LogView`](#interface-LogView) | type | ×0 | ×0 | The log as `appendWith`'s decide sees it under the lock. | `packages/memory-store/ts/log/records.ts:615-622` |
| [`Op`](#interface-Op) | type | ×0 | ×0 |  | `packages/memory-store/ts/log/records.ts:140` |
| [`RecordTool`](#interface-RecordTool) | type | ×0 | ×0 |  | `packages/memory-store/ts/log/records.ts:250-256` |
| [`RecordType`](#interface-RecordType) | type | ×0 | ×0 |  | `packages/memory-store/ts/log/records.ts:107-113` |
| [`Role`](#interface-Role) | class | ×0 | ×0 |  | `packages/memory-store/ts/log/records.ts:696-757` |
| [`Schema`](#interface-Schema) | type | ×0 | ×0 |  | `packages/memory-store/ts/log/records.ts:154-159` |
| [`SchemaOp`](#interface-SchemaOp) | type | ×0 | ×0 |  | `packages/memory-store/ts/log/records.ts:152` |
| [`StaleEdit`](#interface-StaleEdit) | class | ×0 | ×0 | An edit refused because the item changed after its `based_on_seq`; `actions` are the item's lines since. | `packages/memory-store/ts/log/records.ts:242-248` |
| [`boolean`](#interface-boolean) | constant | ×0 | ×0 |  | `packages/memory-store/ts/log/records.ts:83` |
| [`choice`](#interface-choice) | function | ×0 | ×0 |  | `packages/memory-store/ts/log/records.ts:79-82` |
| [`number`](#interface-number) | constant | ×0 | ×0 |  | `packages/memory-store/ts/log/records.ts:73` |
| [`priority`](#interface-priority) | constant | ×0 | ×0 | A number used only for ordering (higher first), never shown; 0 is the lowest. | `packages/memory-store/ts/log/records.ts:78` |
| [`schema`](#interface-schema) | function | ×0 | ×0 | What one audience sees and may edit. The owning record is known once a Log binds the schema. | `packages/memory-store/ts/log/records.ts:177-239` |

<a id="interface-Log"></a>

**`Log`** · `packages/memory-store/ts/log/records.ts:275-604` · class · ×4 files · ×9 uses

```ts
export class Log<F extends Fields = Fields, S = unknown>
```

<a id="interface-Action"></a>

**`Action`** · `packages/memory-store/ts/log/records.ts:141` · type · ×3 files · ×5 uses

```ts
export type Action
```

<a id="interface-Item"></a>

**`Item`** · `packages/memory-store/ts/log/records.ts:105` · type · ×3 files · ×5 uses

```ts
export type Item<F extends Fields = Fields>
```

<a id="interface-record"></a>

**`record`** · `packages/memory-store/ts/log/records.ts:116-131` · function · ×3 files · ×4 uses

```ts
export function record<F extends Fields>(name: string, definition: { describe: string; fields: F }): RecordType<F>
```

<a id="interface-text"></a>

**`text`** · `packages/memory-store/ts/log/records.ts:72` · constant · ×3 files · ×5 uses

```ts
export const text
```

<a id="interface-line"></a>

**`line`** · `packages/memory-store/ts/log/records.ts:71` · constant · ×2 files · ×7 uses

```ts
export const line
```

<a id="interface-Change"></a>

**`Change`** · `packages/memory-store/ts/log/records.ts:607-612` · type · ×1 files · ×1 uses

```ts
export type Change<F extends Fields = Fields>
```

One change `appendWith`'s decide asks for.

<a id="interface-Field"></a>

**`Field`** · `packages/memory-store/ts/log/records.ts:35-46` · type · ×1 files · ×1 uses

```ts
export type Field<Value = unknown>
```

<a id="interface-json"></a>

**`json`** · `packages/memory-store/ts/log/records.ts:85` · function · ×1 files · ×1 uses

```ts
export function json<T = unknown>(options: FieldOptions & { nullable: true }): Field<T | null>
```

Any JSON value, stored as itself; `T` is the caller's claim and is not checked. No default: a missing value is refused.

<a id="interface-lines"></a>

**`lines`** · `packages/memory-store/ts/log/records.ts:75-76` · constant · ×1 files · ×5 uses

```ts
export const lines
```

A list of one-line strings.

<a id="interface-Fold"></a>

**`Fold`** · `packages/memory-store/ts/log/records.ts:144-150` · type · ×0 files · ×0 uses

```ts
export type Fold<S>
```

A consumer's reduction of a log's actions into one state, kept in `<base>.fold` beside the log.

<a id="interface-Folded"></a>

**`Folded`** · `packages/memory-store/ts/log/records.ts:151` · type · ×0 files · ×0 uses

```ts
export type Folded<S>
```

<a id="interface-LogView"></a>

**`LogView`** · `packages/memory-store/ts/log/records.ts:615-622` · type · ×0 files · ×0 uses

```ts
export type LogView<F extends Fields = Fields, S = unknown>
```

The log as `appendWith`'s decide sees it under the lock.

<a id="interface-Op"></a>

**`Op`** · `packages/memory-store/ts/log/records.ts:140` · type · ×0 files · ×0 uses

```ts
export type Op
```

<a id="interface-RecordTool"></a>

**`RecordTool`** · `packages/memory-store/ts/log/records.ts:250-256` · type · ×0 files · ×0 uses

```ts
export type RecordTool
```

<a id="interface-RecordType"></a>

**`RecordType`** · `packages/memory-store/ts/log/records.ts:107-113` · type · ×0 files · ×0 uses

```ts
export type RecordType<F extends Fields = Fields>
```

<a id="interface-Role"></a>

**`Role`** · `packages/memory-store/ts/log/records.ts:696-757` · class · ×0 files · ×0 uses

```ts
export class Role
```

<a id="interface-Schema"></a>

**`Schema`** · `packages/memory-store/ts/log/records.ts:154-159` · type · ×0 files · ×0 uses

```ts
export type Schema
```

<a id="interface-SchemaOp"></a>

**`SchemaOp`** · `packages/memory-store/ts/log/records.ts:152` · type · ×0 files · ×0 uses

```ts
export type SchemaOp
```

<a id="interface-StaleEdit"></a>

**`StaleEdit`** · `packages/memory-store/ts/log/records.ts:242-248` · class · ×0 files · ×0 uses

```ts
export class StaleEdit extends MemoryStoreError
```

An edit refused because the item changed after its `based_on_seq`; `actions` are the item's lines since.

<a id="interface-boolean"></a>

**`boolean`** · `packages/memory-store/ts/log/records.ts:83` · constant · ×0 files · ×0 uses

```ts
export const boolean
```

<a id="interface-choice"></a>

**`choice`** · `packages/memory-store/ts/log/records.ts:79-82` · function · ×0 files · ×0 uses

```ts
export function choice<const Options extends readonly string[], O extends FieldOptions = {}>(options: Options, fieldOptions = {} as O): Field<Typed<Options[number], O>>
```

<a id="interface-number"></a>

**`number`** · `packages/memory-store/ts/log/records.ts:73` · constant · ×0 files · ×0 uses

```ts
export const number
```

<a id="interface-priority"></a>

**`priority`** · `packages/memory-store/ts/log/records.ts:78` · constant · ×0 files · ×0 uses

```ts
export const priority
```

A number used only for ordering (higher first), never shown; 0 is the lowest.

<a id="interface-schema"></a>

**`schema`** · `packages/memory-store/ts/log/records.ts:177-239` · function · ×0 files · ×0 uses

```ts
export function schema(options: SchemaOptions): BoundSchema
```

What one audience sees and may edit. The owning record is known once a Log binds the schema.
