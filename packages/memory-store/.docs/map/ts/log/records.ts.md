# `ts/log/records.ts`

The log primitive: append-only JSON-lines logs of typed items with schemas, optional kept fold, and an agent tool.

A Log is a `.jsonl` file of actions (add, edit, remove, purge, event) on items of one record type; state is replayed from it, and views and tools are rendered through a Schema. A Role bundles logs into one generated tool whose answers are kept short: list gives a compact index, one item in full by id, or the index narrowed by field values; add and edit answer one line. With a Fold, the log keeps the folded state in `<base>.fold`, written under the append lock and rebuilt when missing, stale or of another version. Writes run under a pid lock plus an in-process queue; appendWith lands a batch of add, edit, remove, purge and event changes all or nothing (contract log-batch).

Consumes:
- ts/lock.ts (withLock)
- ts/util.ts (MemoryStoreError, ifMissing, jsonLines, writeAtomic)

Provides:
- Field builders line, text, number, lines, priority, choice, boolean, json; record, schema (whose result also offers bind and index)
- Log (add, edit, remove, purge, event, appendWith, state, folded, get, query, since, render, diff, perform, answer)
- Role.tool(name), StaleEdit
- Types Field, Item, RecordType, Action, Op, Fold, Folded, Change, LogView, Schema, SchemaOp, RecordTool

Invariants:
- Strict reads (contract log-strict-read): a non-blank newline-terminated line that is no action (JSON object with seq number, at and by strings, known op; id string, based_on_seq number, data object, reason string when present) throws corrupt naming file and 1-based line number
- Blank committed lines are skipped and still count for line numbers; the unterminated last line is ignored; a read never writes the log; a missing file reads as no actions
- folded() fast path parses only the last non-blank committed line; its rebuild reads every line strictly
- An append truncates a torn tail first, then writes all lines in one appendFile under the lock
- step runs before any write, so a throwing step writes nothing; the fold file is written after the log and healed by seq comparison
- edit is refused (StaleEdit) when the item changed after based_on_seq; appendWith's edit carries no based_on_seq, decide checks conflicts under the lock
- appendWith checks changes in order against the items as earlier changes leave them; edit needs a live id and at least one known valid field, purge an id with an add line in the file or batch (removed counts); any failure writes nothing
- purge (Log.purge and in a batch) replaces the file atomically: no line of the purged item remains but one id-only purge line, which keeps nextId and seqs unique; a batch without purge is one append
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
- [`ts/user_memory/edit.ts`](../user_memory/edit.ts.md)
- [`ts/user_memory/topics.ts`](../user_memory/topics.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Action`](#interface-Action) | type | ×1 | ×2 |  | `ts/log/records.ts:141` |
| [`Change`](#interface-Change) | type | ×1 | ×1 | One change `appendWith`'s decide asks for. | `ts/log/records.ts:607-612` |
| [`Log`](#interface-Log) | class | ×1 | ×2 |  | `ts/log/records.ts:275-604` |
| [`record`](#interface-record) | function | ×1 | ×1 |  | `ts/log/records.ts:116-131` |
| [`text`](#interface-text) | constant | ×1 | ×1 |  | `ts/log/records.ts:72` |
| [`Field`](#interface-Field) | type | ×0 | ×0 |  | `ts/log/records.ts:35-46` |
| [`Fold`](#interface-Fold) | type | ×0 | ×0 | A consumer's reduction of a log's actions into one state, kept in `&lt;base>.fold` beside the log. | `ts/log/records.ts:144-150` |
| [`Folded`](#interface-Folded) | type | ×0 | ×0 |  | `ts/log/records.ts:151` |
| [`Item`](#interface-Item) | type | ×0 | ×0 |  | `ts/log/records.ts:105` |
| [`LogView`](#interface-LogView) | type | ×0 | ×0 | The log as `appendWith`'s decide sees it under the lock. | `ts/log/records.ts:615-622` |
| [`Op`](#interface-Op) | type | ×0 | ×0 |  | `ts/log/records.ts:140` |
| [`RecordTool`](#interface-RecordTool) | type | ×0 | ×0 |  | `ts/log/records.ts:250-256` |
| [`RecordType`](#interface-RecordType) | type | ×0 | ×0 |  | `ts/log/records.ts:107-113` |
| [`Role`](#interface-Role) | class | ×0 | ×0 |  | `ts/log/records.ts:696-757` |
| [`Schema`](#interface-Schema) | type | ×0 | ×0 |  | `ts/log/records.ts:154-159` |
| [`SchemaOp`](#interface-SchemaOp) | type | ×0 | ×0 |  | `ts/log/records.ts:152` |
| [`StaleEdit`](#interface-StaleEdit) | class | ×0 | ×0 | An edit refused because the item changed after its `based_on_seq`; `actions` are the item's lines since. | `ts/log/records.ts:242-248` |
| [`boolean`](#interface-boolean) | constant | ×0 | ×0 |  | `ts/log/records.ts:83` |
| [`choice`](#interface-choice) | function | ×0 | ×0 |  | `ts/log/records.ts:79-82` |
| [`json`](#interface-json) | function | ×0 | ×0 | Any JSON value, stored as itself; `T` is the caller's claim and is not checked. No default: a missing value is refused. | `ts/log/records.ts:85` |
| [`line`](#interface-line) | constant | ×0 | ×0 |  | `ts/log/records.ts:71` |
| [`lines`](#interface-lines) | constant | ×0 | ×0 | A list of one-line strings. | `ts/log/records.ts:75-76` |
| [`number`](#interface-number) | constant | ×0 | ×0 |  | `ts/log/records.ts:73` |
| [`priority`](#interface-priority) | constant | ×0 | ×0 | A number used only for ordering (higher first), never shown; 0 is the lowest. | `ts/log/records.ts:78` |
| [`schema`](#interface-schema) | function | ×0 | ×0 | What one audience sees and may edit. The owning record is known once a Log binds the schema. | `ts/log/records.ts:177-239` |

<a id="interface-Action"></a>

**`Action`** · `ts/log/records.ts:141` · type · ×1 files · ×2 uses

```ts
export type Action
```

<a id="interface-Change"></a>

**`Change`** · `ts/log/records.ts:607-612` · type · ×1 files · ×1 uses

```ts
export type Change<F extends Fields = Fields>
```

One change `appendWith`'s decide asks for.

<a id="interface-Log"></a>

**`Log`** · `ts/log/records.ts:275-604` · class · ×1 files · ×2 uses

```ts
export class Log<F extends Fields = Fields, S = unknown>
```

<a id="interface-record"></a>

**`record`** · `ts/log/records.ts:116-131` · function · ×1 files · ×1 uses

```ts
export function record<F extends Fields>(name: string, definition: { describe: string; fields: F }): RecordType<F>
```

<a id="interface-text"></a>

**`text`** · `ts/log/records.ts:72` · constant · ×1 files · ×1 uses

```ts
export const text
```

<a id="interface-Field"></a>

**`Field`** · `ts/log/records.ts:35-46` · type · ×0 files · ×0 uses

```ts
export type Field<Value = unknown>
```

<a id="interface-Fold"></a>

**`Fold`** · `ts/log/records.ts:144-150` · type · ×0 files · ×0 uses

```ts
export type Fold<S>
```

A consumer's reduction of a log's actions into one state, kept in `<base>.fold` beside the log.

<a id="interface-Folded"></a>

**`Folded`** · `ts/log/records.ts:151` · type · ×0 files · ×0 uses

```ts
export type Folded<S>
```

<a id="interface-Item"></a>

**`Item`** · `ts/log/records.ts:105` · type · ×0 files · ×0 uses

```ts
export type Item<F extends Fields = Fields>
```

<a id="interface-LogView"></a>

**`LogView`** · `ts/log/records.ts:615-622` · type · ×0 files · ×0 uses

```ts
export type LogView<F extends Fields = Fields, S = unknown>
```

The log as `appendWith`'s decide sees it under the lock.

<a id="interface-Op"></a>

**`Op`** · `ts/log/records.ts:140` · type · ×0 files · ×0 uses

```ts
export type Op
```

<a id="interface-RecordTool"></a>

**`RecordTool`** · `ts/log/records.ts:250-256` · type · ×0 files · ×0 uses

```ts
export type RecordTool
```

<a id="interface-RecordType"></a>

**`RecordType`** · `ts/log/records.ts:107-113` · type · ×0 files · ×0 uses

```ts
export type RecordType<F extends Fields = Fields>
```

<a id="interface-Role"></a>

**`Role`** · `ts/log/records.ts:696-757` · class · ×0 files · ×0 uses

```ts
export class Role
```

<a id="interface-Schema"></a>

**`Schema`** · `ts/log/records.ts:154-159` · type · ×0 files · ×0 uses

```ts
export type Schema
```

<a id="interface-SchemaOp"></a>

**`SchemaOp`** · `ts/log/records.ts:152` · type · ×0 files · ×0 uses

```ts
export type SchemaOp
```

<a id="interface-StaleEdit"></a>

**`StaleEdit`** · `ts/log/records.ts:242-248` · class · ×0 files · ×0 uses

```ts
export class StaleEdit extends MemoryStoreError
```

An edit refused because the item changed after its `based_on_seq`; `actions` are the item's lines since.

<a id="interface-boolean"></a>

**`boolean`** · `ts/log/records.ts:83` · constant · ×0 files · ×0 uses

```ts
export const boolean
```

<a id="interface-choice"></a>

**`choice`** · `ts/log/records.ts:79-82` · function · ×0 files · ×0 uses

```ts
export function choice<const Options extends readonly string[], O extends FieldOptions = {}>(options: Options, fieldOptions = {} as O): Field<Typed<Options[number], O>>
```

<a id="interface-json"></a>

**`json`** · `ts/log/records.ts:85` · function · ×0 files · ×0 uses

```ts
export function json<T = unknown>(options: FieldOptions & { nullable: true }): Field<T | null>
```

Any JSON value, stored as itself; `T` is the caller's claim and is not checked. No default: a missing value is refused.

<a id="interface-line"></a>

**`line`** · `ts/log/records.ts:71` · constant · ×0 files · ×0 uses

```ts
export const line
```

<a id="interface-lines"></a>

**`lines`** · `ts/log/records.ts:75-76` · constant · ×0 files · ×0 uses

```ts
export const lines
```

A list of one-line strings.

<a id="interface-number"></a>

**`number`** · `ts/log/records.ts:73` · constant · ×0 files · ×0 uses

```ts
export const number
```

<a id="interface-priority"></a>

**`priority`** · `ts/log/records.ts:78` · constant · ×0 files · ×0 uses

```ts
export const priority
```

A number used only for ordering (higher first), never shown; 0 is the lowest.

<a id="interface-schema"></a>

**`schema`** · `ts/log/records.ts:177-239` · function · ×0 files · ×0 uses

```ts
export function schema(options: SchemaOptions): BoundSchema
```

What one audience sees and may edit. The owning record is known once a Log binds the schema.
