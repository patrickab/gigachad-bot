# `packages/memory-store/ts/log/records.ts`

Append-only logs of typed records: changes are kept as lines and the current state is replayed from them.

A log keeps who changed what and why, for data that several agents edit, such as a plan's brainstorm. Consumers describe a record's fields, the rules its writes must meet, and what each audience may see and do; from that the module also generates the one tool an agent uses to list and change the records.

Consumes:
- File locks, so that only one writer appends at a time

Provides:
- Current items, changes since a point and a rendered view per audience
- Batches of changes decided under the lock and all checked before any is written, then written in one append or, with a purge, one atomic rewrite
- A generated agent tool over all logs an actor may see
- A hook by which a subclass decides what a tool's list without an id answers
- An optional folded state a consumer computes from the log's actions
- Optional rules of a record across fields and items, enforced on every add and edit whichever way it is written
- Optional limits per audience on which fields an add and an edit may write, apart from what is shown and filterable

Invariants:
- The log file alone is the truth: the folded state beside it is a cache, safe to delete and rebuilt when stale
- Sequence numbers and item ids are never reused, not even after an item is erased
- An edit outside a batch names the last change the caller saw and is refused when the item changed since
- A complete non-blank line that is no valid action fails a read of the whole log as `corrupt`, with file and line number; reading a folded state that is current parses the last line alone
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
- Events change no item; they show in the changes since a point, in diffs and in folds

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
| [`Log`](#interface-Log) | class | ×7 | ×17 |  | `packages/memory-store/ts/log/records.ts:307-652` |
| [`record`](#interface-record) | function | ×7 | ×9 |  | `packages/memory-store/ts/log/records.ts:134-150` |
| [`line`](#interface-line) | constant | ×6 | ×23 |  | `packages/memory-store/ts/log/records.ts:73` |
| [`Item`](#interface-Item) | type | ×5 | ×10 |  | `packages/memory-store/ts/log/records.ts:107` |
| [`text`](#interface-text) | constant | ×5 | ×13 |  | `packages/memory-store/ts/log/records.ts:74` |
| [`Action`](#interface-Action) | type | ×3 | ×5 |  | `packages/memory-store/ts/log/records.ts:160` |
| [`Field`](#interface-Field) | type | ×3 | ×6 |  | `packages/memory-store/ts/log/records.ts:37-48` |
| [`json`](#interface-json) | function | ×3 | ×5 | Any JSON value, stored as itself; `T` is the caller's claim and is not checked. No default: a missing value is refused. | `packages/memory-store/ts/log/records.ts:87` |
| [`lines`](#interface-lines) | constant | ×2 | ×6 | A list of one-line strings. | `packages/memory-store/ts/log/records.ts:77-78` |
| [`Change`](#interface-Change) | type | ×1 | ×1 | One change `appendWith`'s decide asks for. | `packages/memory-store/ts/log/records.ts:655-660` |
| [`RecordTool`](#interface-RecordTool) | type | ×1 | ×1 |  | `packages/memory-store/ts/log/records.ts:284-290` |
| [`RecordType`](#interface-RecordType) | type | ×1 | ×1 |  | `packages/memory-store/ts/log/records.ts:109-117` |
| [`RecordWrite`](#interface-RecordWrite) | type | ×1 | ×1 | An add or edit as a record's `validate` sees it; it is an edit when `items` holds `id`. | `packages/memory-store/ts/log/records.ts:121-130` |
| [`Role`](#interface-Role) | class | ×1 | ×1 |  | `packages/memory-store/ts/log/records.ts:752-818` |
| [`choice`](#interface-choice) | function | ×1 | ×6 |  | `packages/memory-store/ts/log/records.ts:81-84` |
| [`number`](#interface-number) | constant | ×1 | ×1 |  | `packages/memory-store/ts/log/records.ts:75` |
| [`schema`](#interface-schema) | function | ×1 | ×3 | What one audience sees and may edit. The owning record is known once a Log binds the schema. | `packages/memory-store/ts/log/records.ts:207-273` |
| [`Fold`](#interface-Fold) | type | ×0 | ×0 | A consumer's reduction of a log's actions into one state, kept in `&lt;base>.fold` beside the log. | `packages/memory-store/ts/log/records.ts:163-169` |
| [`Folded`](#interface-Folded) | type | ×0 | ×0 |  | `packages/memory-store/ts/log/records.ts:170` |
| [`LogView`](#interface-LogView) | type | ×0 | ×0 | The log as `appendWith`'s decide sees it under the lock. | `packages/memory-store/ts/log/records.ts:663-670` |
| [`Op`](#interface-Op) | type | ×0 | ×0 |  | `packages/memory-store/ts/log/records.ts:159` |
| [`Schema`](#interface-Schema) | type | ×0 | ×0 |  | `packages/memory-store/ts/log/records.ts:176-182` |
| [`SchemaOp`](#interface-SchemaOp) | type | ×0 | ×0 |  | `packages/memory-store/ts/log/records.ts:171` |
| [`StaleEdit`](#interface-StaleEdit) | class | ×0 | ×0 | An edit refused because the item changed after its `based_on_seq`; `actions` are the item's lines since. | `packages/memory-store/ts/log/records.ts:276-282` |
| [`boolean`](#interface-boolean) | constant | ×0 | ×0 |  | `packages/memory-store/ts/log/records.ts:85` |
| [`priority`](#interface-priority) | constant | ×0 | ×0 | A number used only for ordering (higher first), never shown; 0 is the lowest. | `packages/memory-store/ts/log/records.ts:80` |

<a id="interface-Log"></a>

**`Log`** · `packages/memory-store/ts/log/records.ts:307-652` · class · ×7 files · ×17 uses

```ts
export class Log<F extends Fields = Fields, S = unknown>
```

<a id="interface-record"></a>

**`record`** · `packages/memory-store/ts/log/records.ts:134-150` · function · ×7 files · ×9 uses

```ts
export function record<F extends Fields>(name: string, definition: RecordDefinition<F>): RecordType<F>
```

<a id="interface-line"></a>

**`line`** · `packages/memory-store/ts/log/records.ts:73` · constant · ×6 files · ×23 uses

```ts
export const line
```

<a id="interface-Item"></a>

**`Item`** · `packages/memory-store/ts/log/records.ts:107` · type · ×5 files · ×10 uses

```ts
export type Item<F extends Fields = Fields>
```

<a id="interface-text"></a>

**`text`** · `packages/memory-store/ts/log/records.ts:74` · constant · ×5 files · ×13 uses

```ts
export const text
```

<a id="interface-Action"></a>

**`Action`** · `packages/memory-store/ts/log/records.ts:160` · type · ×3 files · ×5 uses

```ts
export type Action
```

<a id="interface-Field"></a>

**`Field`** · `packages/memory-store/ts/log/records.ts:37-48` · type · ×3 files · ×6 uses

```ts
export type Field<Value = unknown>
```

<a id="interface-json"></a>

**`json`** · `packages/memory-store/ts/log/records.ts:87` · function · ×3 files · ×5 uses

```ts
export function json<T = unknown>(options: FieldOptions & { nullable: true }): Field<T | null>
```

Any JSON value, stored as itself; `T` is the caller's claim and is not checked. No default: a missing value is refused.

<a id="interface-lines"></a>

**`lines`** · `packages/memory-store/ts/log/records.ts:77-78` · constant · ×2 files · ×6 uses

```ts
export const lines
```

A list of one-line strings.

<a id="interface-Change"></a>

**`Change`** · `packages/memory-store/ts/log/records.ts:655-660` · type · ×1 files · ×1 uses

```ts
export type Change<F extends Fields = Fields>
```

One change `appendWith`'s decide asks for.

<a id="interface-RecordTool"></a>

**`RecordTool`** · `packages/memory-store/ts/log/records.ts:284-290` · type · ×1 files · ×1 uses

```ts
export type RecordTool
```

<a id="interface-RecordType"></a>

**`RecordType`** · `packages/memory-store/ts/log/records.ts:109-117` · type · ×1 files · ×1 uses

```ts
export type RecordType<F extends Fields = Fields>
```

<a id="interface-RecordWrite"></a>

**`RecordWrite`** · `packages/memory-store/ts/log/records.ts:121-130` · type · ×1 files · ×1 uses

```ts
export type RecordWrite<F extends Fields = Fields>
```

An add or edit as a record's `validate` sees it; it is an edit when `items` holds `id`.

<a id="interface-Role"></a>

**`Role`** · `packages/memory-store/ts/log/records.ts:752-818` · class · ×1 files · ×1 uses

```ts
export class Role
```

<a id="interface-choice"></a>

**`choice`** · `packages/memory-store/ts/log/records.ts:81-84` · function · ×1 files · ×6 uses

```ts
export function choice<const Options extends readonly string[], O extends FieldOptions = {}>(options: Options, fieldOptions = {} as O): Field<Typed<Options[number], O>>
```

<a id="interface-number"></a>

**`number`** · `packages/memory-store/ts/log/records.ts:75` · constant · ×1 files · ×1 uses

```ts
export const number
```

<a id="interface-schema"></a>

**`schema`** · `packages/memory-store/ts/log/records.ts:207-273` · function · ×1 files · ×3 uses

```ts
export function schema(options: SchemaOptions): BoundSchema
```

What one audience sees and may edit. The owning record is known once a Log binds the schema.

<a id="interface-Fold"></a>

**`Fold`** · `packages/memory-store/ts/log/records.ts:163-169` · type · ×0 files · ×0 uses

```ts
export type Fold<S>
```

A consumer's reduction of a log's actions into one state, kept in `<base>.fold` beside the log.

<a id="interface-Folded"></a>

**`Folded`** · `packages/memory-store/ts/log/records.ts:170` · type · ×0 files · ×0 uses

```ts
export type Folded<S>
```

<a id="interface-LogView"></a>

**`LogView`** · `packages/memory-store/ts/log/records.ts:663-670` · type · ×0 files · ×0 uses

```ts
export type LogView<F extends Fields = Fields, S = unknown>
```

The log as `appendWith`'s decide sees it under the lock.

<a id="interface-Op"></a>

**`Op`** · `packages/memory-store/ts/log/records.ts:159` · type · ×0 files · ×0 uses

```ts
export type Op
```

<a id="interface-Schema"></a>

**`Schema`** · `packages/memory-store/ts/log/records.ts:176-182` · type · ×0 files · ×0 uses

```ts
export type Schema
```

<a id="interface-SchemaOp"></a>

**`SchemaOp`** · `packages/memory-store/ts/log/records.ts:171` · type · ×0 files · ×0 uses

```ts
export type SchemaOp
```

<a id="interface-StaleEdit"></a>

**`StaleEdit`** · `packages/memory-store/ts/log/records.ts:276-282` · class · ×0 files · ×0 uses

```ts
export class StaleEdit extends MemoryStoreError
```

An edit refused because the item changed after its `based_on_seq`; `actions` are the item's lines since.

<a id="interface-boolean"></a>

**`boolean`** · `packages/memory-store/ts/log/records.ts:85` · constant · ×0 files · ×0 uses

```ts
export const boolean
```

<a id="interface-priority"></a>

**`priority`** · `packages/memory-store/ts/log/records.ts:80` · constant · ×0 files · ×0 uses

```ts
export const priority
```

A number used only for ordering (higher first), never shown; 0 is the lowest.
