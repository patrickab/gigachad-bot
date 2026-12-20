# `ts/log/records.ts`

The log primitive: append-only JSON-lines logs of typed items with schemas, optional kept fold, and an agent tool.

A Log is a `.jsonl` file of actions (add, edit, remove, purge, event) on items of one record type; state is replayed from it, and views and tools are rendered through a Schema. A Role bundles logs into one generated tool whose answers are kept short: list gives a compact index, one item in full by id, or the index narrowed by field values; add and edit answer one line. With a Fold, the log keeps the folded state in `<base>.fold`, written under the append lock and rebuilt when missing, stale or of another version. Writes run under a pid lock plus an in-process queue.

Consumes:
- ts/lock.ts (withLock)
- ts/util.ts (MemoryStoreError, ifMissing, jsonLines, writeAtomic)

Provides:
- Field builders line, text, number, lines, priority, choice, boolean, json; record, schema (whose result also offers bind and index)
- Log (add, edit, remove, purge, event, appendWith, state, folded, get, query, since, render, diff, perform, answer)
- Role.tool(name), StaleEdit
- Types Field, Item, RecordType, Action, Op, Fold, Folded, Change, LogView, Schema, SchemaOp, RecordTool

Invariants:
- Strict reads: a newline-terminated line that is not a JSON object throws corrupt naming file and line; the unterminated last line is ignored
- An append truncates a torn tail first, then writes all lines in one appendFile under the lock
- step runs before the append, so a throwing step writes nothing; the fold file is written after the append and healed by seq comparison
- edit is refused (StaleEdit) when the item changed after based_on_seq
- Log file must end in .jsonl; lock is `<base>.lock`, fold `<base>.fold` (neither ends in .json or .md so store listings skip them)
- Index and list filters use only the schema's fields of kind line, number, choice, boolean; no consumer record or field name is known here
- answer: list answers `<id> seq <n> | field: value ...` lines (null/empty omitted, priority order) or `no items`; list with id answers Schema.render([item]) or not_found; id plus filters is invalid; add/edit answer `<op> <id> seq <n>`
- list writes nothing and takes no lock

State:
- LOCAL_QUEUES: per-lock-path promise queue within the process
- Files: <base>.jsonl, <base>.lock, <base>.fold

## Directory

- [`ts/log/`](../log.md)

## Imports

- [`ts/lock.ts`](../lock.ts.md)
- [`ts/util.ts`](../util.ts.md)

## Imported by

- [`ts/log/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Action`](#interface-Action) | type | ×0 | ×0 |  | `ts/log/records.ts:136` |
| [`Change`](#interface-Change) | type | ×0 | ×0 | One change `appendWith`'s decide asks for. | `ts/log/records.ts:576-579` |
| [`Field`](#interface-Field) | type | ×0 | ×0 |  | `ts/log/records.ts:30-41` |
| [`Fold`](#interface-Fold) | type | ×0 | ×0 | A consumer's reduction of a log's actions into one state, kept in `&lt;base>.fold` beside the log. | `ts/log/records.ts:139-145` |
| [`Folded`](#interface-Folded) | type | ×0 | ×0 |  | `ts/log/records.ts:146` |
| [`Item`](#interface-Item) | type | ×0 | ×0 |  | `ts/log/records.ts:100` |
| [`Log`](#interface-Log) | class | ×0 | ×0 |  | `ts/log/records.ts:270-573` |
| [`LogView`](#interface-LogView) | type | ×0 | ×0 | The log as `appendWith`'s decide sees it under the lock. | `ts/log/records.ts:582-589` |
| [`Op`](#interface-Op) | type | ×0 | ×0 |  | `ts/log/records.ts:135` |
| [`RecordTool`](#interface-RecordTool) | type | ×0 | ×0 |  | `ts/log/records.ts:245-251` |
| [`RecordType`](#interface-RecordType) | type | ×0 | ×0 |  | `ts/log/records.ts:102-108` |
| [`Role`](#interface-Role) | class | ×0 | ×0 |  | `ts/log/records.ts:637-698` |
| [`Schema`](#interface-Schema) | type | ×0 | ×0 |  | `ts/log/records.ts:149-154` |
| [`SchemaOp`](#interface-SchemaOp) | type | ×0 | ×0 |  | `ts/log/records.ts:147` |
| [`StaleEdit`](#interface-StaleEdit) | class | ×0 | ×0 | An edit refused because the item changed after its `based_on_seq`; `actions` are the item's lines since. | `ts/log/records.ts:237-243` |
| [`boolean`](#interface-boolean) | constant | ×0 | ×0 |  | `ts/log/records.ts:78` |
| [`choice`](#interface-choice) | function | ×0 | ×0 |  | `ts/log/records.ts:74-77` |
| [`json`](#interface-json) | function | ×0 | ×0 | Any JSON value, stored as itself; `T` is the caller's claim and is not checked. No default: a missing value is refused. | `ts/log/records.ts:80` |
| [`line`](#interface-line) | constant | ×0 | ×0 |  | `ts/log/records.ts:66` |
| [`lines`](#interface-lines) | constant | ×0 | ×0 | A list of one-line strings. | `ts/log/records.ts:70-71` |
| [`number`](#interface-number) | constant | ×0 | ×0 |  | `ts/log/records.ts:68` |
| [`priority`](#interface-priority) | constant | ×0 | ×0 | A number used only for ordering (higher first), never shown; 0 is the lowest. | `ts/log/records.ts:73` |
| [`record`](#interface-record) | function | ×0 | ×0 |  | `ts/log/records.ts:111-126` |
| [`schema`](#interface-schema) | function | ×0 | ×0 | What one audience sees and may edit. The owning record is known once a Log binds the schema. | `ts/log/records.ts:172-234` |
| [`text`](#interface-text) | constant | ×0 | ×0 |  | `ts/log/records.ts:67` |

<a id="interface-Action"></a>

**`Action`** · `ts/log/records.ts:136` · type · ×0 files · ×0 uses

```ts
export type Action
```

<a id="interface-Change"></a>

**`Change`** · `ts/log/records.ts:576-579` · type · ×0 files · ×0 uses

```ts
export type Change<F extends Fields = Fields>
```

One change `appendWith`'s decide asks for.

<a id="interface-Field"></a>

**`Field`** · `ts/log/records.ts:30-41` · type · ×0 files · ×0 uses

```ts
export type Field<Value = unknown>
```

<a id="interface-Fold"></a>

**`Fold`** · `ts/log/records.ts:139-145` · type · ×0 files · ×0 uses

```ts
export type Fold<S>
```

A consumer's reduction of a log's actions into one state, kept in `<base>.fold` beside the log.

<a id="interface-Folded"></a>

**`Folded`** · `ts/log/records.ts:146` · type · ×0 files · ×0 uses

```ts
export type Folded<S>
```

<a id="interface-Item"></a>

**`Item`** · `ts/log/records.ts:100` · type · ×0 files · ×0 uses

```ts
export type Item<F extends Fields = Fields>
```

<a id="interface-Log"></a>

**`Log`** · `ts/log/records.ts:270-573` · class · ×0 files · ×0 uses

```ts
export class Log<F extends Fields = Fields, S = unknown>
```

<a id="interface-LogView"></a>

**`LogView`** · `ts/log/records.ts:582-589` · type · ×0 files · ×0 uses

```ts
export type LogView<F extends Fields = Fields, S = unknown>
```

The log as `appendWith`'s decide sees it under the lock.

<a id="interface-Op"></a>

**`Op`** · `ts/log/records.ts:135` · type · ×0 files · ×0 uses

```ts
export type Op
```

<a id="interface-RecordTool"></a>

**`RecordTool`** · `ts/log/records.ts:245-251` · type · ×0 files · ×0 uses

```ts
export type RecordTool
```

<a id="interface-RecordType"></a>

**`RecordType`** · `ts/log/records.ts:102-108` · type · ×0 files · ×0 uses

```ts
export type RecordType<F extends Fields = Fields>
```

<a id="interface-Role"></a>

**`Role`** · `ts/log/records.ts:637-698` · class · ×0 files · ×0 uses

```ts
export class Role
```

<a id="interface-Schema"></a>

**`Schema`** · `ts/log/records.ts:149-154` · type · ×0 files · ×0 uses

```ts
export type Schema
```

<a id="interface-SchemaOp"></a>

**`SchemaOp`** · `ts/log/records.ts:147` · type · ×0 files · ×0 uses

```ts
export type SchemaOp
```

<a id="interface-StaleEdit"></a>

**`StaleEdit`** · `ts/log/records.ts:237-243` · class · ×0 files · ×0 uses

```ts
export class StaleEdit extends MemoryStoreError
```

An edit refused because the item changed after its `based_on_seq`; `actions` are the item's lines since.

<a id="interface-boolean"></a>

**`boolean`** · `ts/log/records.ts:78` · constant · ×0 files · ×0 uses

```ts
export const boolean
```

<a id="interface-choice"></a>

**`choice`** · `ts/log/records.ts:74-77` · function · ×0 files · ×0 uses

```ts
export function choice<const Options extends readonly string[], O extends FieldOptions = {}>(options: Options, fieldOptions = {} as O): Field<Typed<Options[number], O>>
```

<a id="interface-json"></a>

**`json`** · `ts/log/records.ts:80` · function · ×0 files · ×0 uses

```ts
export function json<T = unknown>(options: FieldOptions & { nullable: true }): Field<T | null>
```

Any JSON value, stored as itself; `T` is the caller's claim and is not checked. No default: a missing value is refused.

<a id="interface-line"></a>

**`line`** · `ts/log/records.ts:66` · constant · ×0 files · ×0 uses

```ts
export const line
```

<a id="interface-lines"></a>

**`lines`** · `ts/log/records.ts:70-71` · constant · ×0 files · ×0 uses

```ts
export const lines
```

A list of one-line strings.

<a id="interface-number"></a>

**`number`** · `ts/log/records.ts:68` · constant · ×0 files · ×0 uses

```ts
export const number
```

<a id="interface-priority"></a>

**`priority`** · `ts/log/records.ts:73` · constant · ×0 files · ×0 uses

```ts
export const priority
```

A number used only for ordering (higher first), never shown; 0 is the lowest.

<a id="interface-record"></a>

**`record`** · `ts/log/records.ts:111-126` · function · ×0 files · ×0 uses

```ts
export function record<F extends Fields>(name: string, definition: { describe: string; fields: F }): RecordType<F>
```

<a id="interface-schema"></a>

**`schema`** · `ts/log/records.ts:172-234` · function · ×0 files · ×0 uses

```ts
export function schema(options: SchemaOptions): BoundSchema
```

What one audience sees and may edit. The owning record is known once a Log binds the schema.

<a id="interface-text"></a>

**`text`** · `ts/log/records.ts:67` · constant · ×0 files · ×0 uses

```ts
export const text
```
