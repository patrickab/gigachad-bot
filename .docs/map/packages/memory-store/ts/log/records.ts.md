# `packages/memory-store/ts/log/records.ts`

Append-only logs of typed records: every change is kept as a line and the current state is replayed from it.

A log keeps who changed what and why, for data that several agents edit, such as a plan's brainstorm. Consumers describe a record's fields, the rules its writes must meet, and what each audience may see and do; from that the module also generates the one tool an agent uses to list and change the records.

Consumes:
- File locks, so that only one writer appends at a time

Provides:
- Current items, changes since a point and a rendered view per audience
- Batches of changes decided under the lock and written all or nothing
- A generated agent tool over all logs an actor may see
- An optional folded state a consumer computes from the log's actions
- Optional rules of a record across fields and items, enforced on every add and edit whichever way it is written
- Optional limits per audience on which fields an add and an edit may write, apart from what is shown and filterable

Invariants:
- The log file alone is the truth: the folded state beside it is a cache, safe to delete and rebuilt when stale
- Sequence numbers and item ids are never reused, not even after an item is erased
- An edit names the last change the caller saw and is refused when the item changed since
- A complete line that is no valid action fails the read as `corrupt`, with file and line number
- A fold's step is pure, and its version changes whenever the step or the state's shape does
- A new write path for adds or edits must run the record's rule under the lock, before anything is written

State:
- `<base>.jsonl` holds the log, `<base>.lock` its lock, `<base>.fold` the cached folded state

Facts:
- An unterminated last line is an append in progress or a torn one: readers ignore it, the next append cuts it off
- Purging rewrites the whole file without the item's earlier lines; removing only appends a line, so the content stays in the file
- The function deciding a batch must not write to the same log: it runs inside the lock that write would wait for
- Batch edits carry no sequence check: the deciding function must detect conflicts itself
- A record's rule is never run on reading, so items older than the rule can violate it
- Write limits per audience bind the generated tool and `perform` only; direct adds, edits and batches may write any field
- A record field named `id`, `based_on_seq` or `reason` cannot be set through the generated tool, whose own parameters overwrite it
- Events change no item; they show only in diffs and folds

## Directory

- [`packages/memory-store/ts/log/`](../log.md)

## Imports

- [`packages/memory-store/ts/lock.ts`](../lock.ts.md)
- [`packages/memory-store/ts/util.ts`](../util.ts.md)

## Imported by

- [`packages/memory-store/ts/log/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Log`](#interface-Log) | class | ×5 | ×11 |  | `packages/memory-store/ts/log/records.ts:273-593` |
| [`record`](#interface-record) | function | ×4 | ×5 |  | `packages/memory-store/ts/log/records.ts:116-131` |
| [`text`](#interface-text) | constant | ×4 | ×6 |  | `packages/memory-store/ts/log/records.ts:72` |
| [`Action`](#interface-Action) | type | ×3 | ×5 |  | `packages/memory-store/ts/log/records.ts:141` |
| [`Item`](#interface-Item) | type | ×3 | ×5 |  | `packages/memory-store/ts/log/records.ts:105` |
| [`line`](#interface-line) | constant | ×3 | ×10 |  | `packages/memory-store/ts/log/records.ts:71` |
| [`Change`](#interface-Change) | type | ×1 | ×1 | One change `appendWith`'s decide asks for. | `packages/memory-store/ts/log/records.ts:596-601` |
| [`Field`](#interface-Field) | type | ×1 | ×1 |  | `packages/memory-store/ts/log/records.ts:35-46` |
| [`json`](#interface-json) | function | ×1 | ×1 | Any JSON value, stored as itself; `T` is the caller's claim and is not checked. No default: a missing value is refused. | `packages/memory-store/ts/log/records.ts:85` |
| [`lines`](#interface-lines) | constant | ×1 | ×5 | A list of one-line strings. | `packages/memory-store/ts/log/records.ts:75-76` |
| [`Fold`](#interface-Fold) | type | ×0 | ×0 | A consumer's reduction of a log's actions into one state, kept in `&lt;base>.fold` beside the log. | `packages/memory-store/ts/log/records.ts:144-150` |
| [`Folded`](#interface-Folded) | type | ×0 | ×0 |  | `packages/memory-store/ts/log/records.ts:151` |
| [`LogView`](#interface-LogView) | type | ×0 | ×0 | The log as `appendWith`'s decide sees it under the lock. | `packages/memory-store/ts/log/records.ts:604-611` |
| [`Op`](#interface-Op) | type | ×0 | ×0 |  | `packages/memory-store/ts/log/records.ts:140` |
| [`RecordTool`](#interface-RecordTool) | type | ×0 | ×0 |  | `packages/memory-store/ts/log/records.ts:250-256` |
| [`RecordType`](#interface-RecordType) | type | ×0 | ×0 |  | `packages/memory-store/ts/log/records.ts:107-113` |
| [`Role`](#interface-Role) | class | ×0 | ×0 |  | `packages/memory-store/ts/log/records.ts:685-746` |
| [`Schema`](#interface-Schema) | type | ×0 | ×0 |  | `packages/memory-store/ts/log/records.ts:154-159` |
| [`SchemaOp`](#interface-SchemaOp) | type | ×0 | ×0 |  | `packages/memory-store/ts/log/records.ts:152` |
| [`StaleEdit`](#interface-StaleEdit) | class | ×0 | ×0 | An edit refused because the item changed after its `based_on_seq`; `actions` are the item's lines since. | `packages/memory-store/ts/log/records.ts:242-248` |
| [`boolean`](#interface-boolean) | constant | ×0 | ×0 |  | `packages/memory-store/ts/log/records.ts:83` |
| [`choice`](#interface-choice) | function | ×0 | ×0 |  | `packages/memory-store/ts/log/records.ts:79-82` |
| [`number`](#interface-number) | constant | ×0 | ×0 |  | `packages/memory-store/ts/log/records.ts:73` |
| [`priority`](#interface-priority) | constant | ×0 | ×0 | A number used only for ordering (higher first), never shown; 0 is the lowest. | `packages/memory-store/ts/log/records.ts:78` |
| [`schema`](#interface-schema) | function | ×0 | ×0 | What one audience sees and may edit. The owning record is known once a Log binds the schema. | `packages/memory-store/ts/log/records.ts:177-239` |

<a id="interface-Log"></a>

**`Log`** · `packages/memory-store/ts/log/records.ts:273-593` · class · ×5 files · ×11 uses

```ts
export class Log<F extends Fields = Fields, S = unknown>
```

<a id="interface-record"></a>

**`record`** · `packages/memory-store/ts/log/records.ts:116-131` · function · ×4 files · ×5 uses

```ts
export function record<F extends Fields>(name: string, definition: { describe: string; fields: F }): RecordType<F>
```

<a id="interface-text"></a>

**`text`** · `packages/memory-store/ts/log/records.ts:72` · constant · ×4 files · ×6 uses

```ts
export const text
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

<a id="interface-line"></a>

**`line`** · `packages/memory-store/ts/log/records.ts:71` · constant · ×3 files · ×10 uses

```ts
export const line
```

<a id="interface-Change"></a>

**`Change`** · `packages/memory-store/ts/log/records.ts:596-601` · type · ×1 files · ×1 uses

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

**`LogView`** · `packages/memory-store/ts/log/records.ts:604-611` · type · ×0 files · ×0 uses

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

**`Role`** · `packages/memory-store/ts/log/records.ts:685-746` · class · ×0 files · ×0 uses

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
