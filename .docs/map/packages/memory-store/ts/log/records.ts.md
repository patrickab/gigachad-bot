# `packages/memory-store/ts/log/records.ts`

Append-only logs of typed records: changes are kept as lines and the current state is replayed from them.

A log keeps who changed what and why, for data that several agents edit, such as a plan's brainstorm. Consumers describe a record's fields, the rules its writes must meet, and what each audience may see and do; from that the module also generates the one tool an agent uses to list and change the records.

Consumes:
- File locks, so that only one writer appends at a time

Provides:
- Current items, changes since a point and a rendered view per audience, whose index lines a consumer can extend
- Batches of changes decided under the lock and all checked before any is written, then written in one append or, with a purge, one atomic rewrite
- A generated agent tool over all logs an actor may see
- A hook by which a subclass decides what a tool's list without an id answers
- An optional folded state a consumer computes from the log's actions
- Optional rules of a record across fields and items on adds and edits: one judged change by change, one judged once on the state a whole write ends in
- Optional limits per audience on which fields an add and an edit may write, apart from what is shown and filterable
- The item id format and the next id number of a log, for consumers that build their own lines

Invariants:
- The log file alone is the truth: the folded state beside it is a cache, safe to delete and rebuilt when stale
- Sequence numbers and item ids are never reused, not even after an item is erased
- An edit outside a batch names the last change the caller saw and is refused when the item changed since
- A complete non-blank line that is no valid action fails a read of the whole log as `corrupt`, with file and line number; reading a folded state that is current parses the last line alone
- A fold's step is pure, and its version changes whenever the step or the state's shape does
- A new write path for adds or edits must run both of the record's rules under the lock, before anything is written

State:
- `<base>.jsonl` holds the log, `<base>.lock` its lock, `<base>.fold` the cached folded state

Facts:
- An unterminated last line is an append in progress or a torn one: readers ignore it, the next append cuts it off
- Purging rewrites the whole file without the item's earlier lines; removing only appends a line, so the content stays in the file
- The function deciding a batch must not write to the same log: it runs inside the lock that write would wait for
- Batch edits carry no sequence check: the deciding function must detect conflicts itself
- A record's rules are never run on reading, so items older than a rule can violate it
- The whole-write rule is not called for a write without an add or edit, so a remove or purge can leave a state it would refuse
- The whole-write rule's list of changes names an item once per change, also one the same batch removes again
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
| [`Log`](#interface-Log) | class | ×7 | ×16 |  | `packages/memory-store/ts/log/records.ts:293-613` |
| [`record`](#interface-record) | function | ×7 | ×8 |  | `packages/memory-store/ts/log/records.ts:117-134` |
| [`line`](#interface-line) | constant | ×6 | ×31 |  | `packages/memory-store/ts/log/records.ts:55` |
| [`Action`](#interface-Action) | type | ×5 | ×7 |  | `packages/memory-store/ts/log/records.ts:144` |
| [`Item`](#interface-Item) | type | ×5 | ×8 |  | `packages/memory-store/ts/log/records.ts:88` |
| [`text`](#interface-text) | constant | ×5 | ×13 |  | `packages/memory-store/ts/log/records.ts:56` |
| [`json`](#interface-json) | function | ×4 | ×9 | Any JSON value; `T` is not checked. A missing value is refused unless the field is nullable. | `packages/memory-store/ts/log/records.ts:69` |
| [`Change`](#interface-Change) | type | ×3 | ×4 |  | `packages/memory-store/ts/log/records.ts:615-620` |
| [`Field`](#interface-Field) | type | ×3 | ×8 |  | `packages/memory-store/ts/log/records.ts:19-30` |
| [`lines`](#interface-lines) | constant | ×2 | ×6 | A list of one-line strings. | `packages/memory-store/ts/log/records.ts:59-60` |
| [`LogView`](#interface-LogView) | type | ×1 | ×1 |  | `packages/memory-store/ts/log/records.ts:622-628` |
| [`RecordType`](#interface-RecordType) | type | ×1 | ×1 |  | `packages/memory-store/ts/log/records.ts:90-100` |
| [`RecordWrite`](#interface-RecordWrite) | type | ×1 | ×1 | An add or edit as a record's `validate` sees it; it is an edit when `items` holds `id`. | `packages/memory-store/ts/log/records.ts:104-113` |
| [`choice`](#interface-choice) | function | ×1 | ×6 |  | `packages/memory-store/ts/log/records.ts:63-66` |
| [`itemId`](#interface-itemId) | constant | ×1 | ×1 | The id of the record's item number `number`. | `packages/memory-store/ts/log/records.ts:642` |
| [`nextIdNumber`](#interface-nextIdNumber) | constant | ×1 | ×1 | The number in the id that a log holding `actions` gives its next add. | `packages/memory-store/ts/log/records.ts:639` |
| [`schema`](#interface-schema) | function | ×1 | ×1 | What one audience sees and may edit. | `packages/memory-store/ts/log/records.ts:192-259` |
| [`Fold`](#interface-Fold) | type | ×0 | ×0 | A reduction of a log's actions into one state, cached beside the log. | `packages/memory-store/ts/log/records.ts:147-153` |
| [`Folded`](#interface-Folded) | type | ×0 | ×0 |  | `packages/memory-store/ts/log/records.ts:154` |
| [`Op`](#interface-Op) | type | ×0 | ×0 |  | `packages/memory-store/ts/log/records.ts:143` |
| [`RecordTool`](#interface-RecordTool) | type | ×0 | ×0 |  | `packages/memory-store/ts/log/records.ts:270-276` |
| [`Role`](#interface-Role) | class | ×0 | ×0 |  | `packages/memory-store/ts/log/records.ts:706-771` |
| [`Schema`](#interface-Schema) | type | ×0 | ×0 |  | `packages/memory-store/ts/log/records.ts:160-166` |
| [`SchemaOp`](#interface-SchemaOp) | type | ×0 | ×0 |  | `packages/memory-store/ts/log/records.ts:155` |
| [`StaleEdit`](#interface-StaleEdit) | class | ×0 | ×0 | An edit refused because the item changed after its `based_on_seq`; `actions` are the item's lines since. | `packages/memory-store/ts/log/records.ts:262-268` |
| [`boolean`](#interface-boolean) | constant | ×0 | ×0 |  | `packages/memory-store/ts/log/records.ts:67` |
| [`number`](#interface-number) | constant | ×0 | ×0 |  | `packages/memory-store/ts/log/records.ts:57` |
| [`priority`](#interface-priority) | constant | ×0 | ×0 | A number used only for ordering (higher first), never shown; 0 is the lowest. | `packages/memory-store/ts/log/records.ts:62` |

<a id="interface-Log"></a>

**`Log`** · `packages/memory-store/ts/log/records.ts:293-613` · class · ×7 files · ×16 uses

```ts
export class Log<F extends Fields = Fields, S = unknown>
```

<a id="interface-record"></a>

**`record`** · `packages/memory-store/ts/log/records.ts:117-134` · function · ×7 files · ×8 uses

```ts
export function record<F extends Fields>(name: string, definition: RecordDefinition<F>): RecordType<F>
```

<a id="interface-line"></a>

**`line`** · `packages/memory-store/ts/log/records.ts:55` · constant · ×6 files · ×31 uses

```ts
export const line
```

<a id="interface-Action"></a>

**`Action`** · `packages/memory-store/ts/log/records.ts:144` · type · ×5 files · ×7 uses

```ts
export type Action
```

<a id="interface-Item"></a>

**`Item`** · `packages/memory-store/ts/log/records.ts:88` · type · ×5 files · ×8 uses

```ts
export type Item<F extends Fields = Fields>
```

<a id="interface-text"></a>

**`text`** · `packages/memory-store/ts/log/records.ts:56` · constant · ×5 files · ×13 uses

```ts
export const text
```

<a id="interface-json"></a>

**`json`** · `packages/memory-store/ts/log/records.ts:69` · function · ×4 files · ×9 uses

```ts
export function json<T = unknown>(options: FieldOptions & { nullable: true }): Field<T | null>
```

Any JSON value; `T` is not checked. A missing value is refused unless the field is nullable.

<a id="interface-Change"></a>

**`Change`** · `packages/memory-store/ts/log/records.ts:615-620` · type · ×3 files · ×4 uses

```ts
export type Change<F extends Fields = Fields>
```

<a id="interface-Field"></a>

**`Field`** · `packages/memory-store/ts/log/records.ts:19-30` · type · ×3 files · ×8 uses

```ts
export type Field<Value = unknown>
```

<a id="interface-lines"></a>

**`lines`** · `packages/memory-store/ts/log/records.ts:59-60` · constant · ×2 files · ×6 uses

```ts
export const lines
```

A list of one-line strings.

<a id="interface-LogView"></a>

**`LogView`** · `packages/memory-store/ts/log/records.ts:622-628` · type · ×1 files · ×1 uses

```ts
export type LogView<F extends Fields = Fields, S = unknown>
```

<a id="interface-RecordType"></a>

**`RecordType`** · `packages/memory-store/ts/log/records.ts:90-100` · type · ×1 files · ×1 uses

```ts
export type RecordType<F extends Fields = Fields>
```

<a id="interface-RecordWrite"></a>

**`RecordWrite`** · `packages/memory-store/ts/log/records.ts:104-113` · type · ×1 files · ×1 uses

```ts
export type RecordWrite<F extends Fields = Fields>
```

An add or edit as a record's `validate` sees it; it is an edit when `items` holds `id`.

<a id="interface-choice"></a>

**`choice`** · `packages/memory-store/ts/log/records.ts:63-66` · function · ×1 files · ×6 uses

```ts
export function choice<const Options extends readonly string[], O extends FieldOptions = {}>(options: Options, fieldOptions = {} as O): Field<Typed<Options[number], O>>
```

<a id="interface-itemId"></a>

**`itemId`** · `packages/memory-store/ts/log/records.ts:642` · constant · ×1 files · ×1 uses

```ts
export const itemId
```

The id of the record's item number `number`.

<a id="interface-nextIdNumber"></a>

**`nextIdNumber`** · `packages/memory-store/ts/log/records.ts:639` · constant · ×1 files · ×1 uses

```ts
export const nextIdNumber
```

The number in the id that a log holding `actions` gives its next add.

<a id="interface-schema"></a>

**`schema`** · `packages/memory-store/ts/log/records.ts:192-259` · function · ×1 files · ×1 uses

```ts
export function schema(options: SchemaOptions): BoundSchema
```

What one audience sees and may edit.

<a id="interface-Fold"></a>

**`Fold`** · `packages/memory-store/ts/log/records.ts:147-153` · type · ×0 files · ×0 uses

```ts
export type Fold<S>
```

A reduction of a log's actions into one state, cached beside the log.

<a id="interface-Folded"></a>

**`Folded`** · `packages/memory-store/ts/log/records.ts:154` · type · ×0 files · ×0 uses

```ts
export type Folded<S>
```

<a id="interface-Op"></a>

**`Op`** · `packages/memory-store/ts/log/records.ts:143` · type · ×0 files · ×0 uses

```ts
export type Op
```

<a id="interface-RecordTool"></a>

**`RecordTool`** · `packages/memory-store/ts/log/records.ts:270-276` · type · ×0 files · ×0 uses

```ts
export type RecordTool
```

<a id="interface-Role"></a>

**`Role`** · `packages/memory-store/ts/log/records.ts:706-771` · class · ×0 files · ×0 uses

```ts
export class Role
```

<a id="interface-Schema"></a>

**`Schema`** · `packages/memory-store/ts/log/records.ts:160-166` · type · ×0 files · ×0 uses

```ts
export type Schema
```

<a id="interface-SchemaOp"></a>

**`SchemaOp`** · `packages/memory-store/ts/log/records.ts:155` · type · ×0 files · ×0 uses

```ts
export type SchemaOp
```

<a id="interface-StaleEdit"></a>

**`StaleEdit`** · `packages/memory-store/ts/log/records.ts:262-268` · class · ×0 files · ×0 uses

```ts
export class StaleEdit extends MemoryStoreError
```

An edit refused because the item changed after its `based_on_seq`; `actions` are the item's lines since.

<a id="interface-boolean"></a>

**`boolean`** · `packages/memory-store/ts/log/records.ts:67` · constant · ×0 files · ×0 uses

```ts
export const boolean
```

<a id="interface-number"></a>

**`number`** · `packages/memory-store/ts/log/records.ts:57` · constant · ×0 files · ×0 uses

```ts
export const number
```

<a id="interface-priority"></a>

**`priority`** · `packages/memory-store/ts/log/records.ts:62` · constant · ×0 files · ×0 uses

```ts
export const priority
```

A number used only for ordering (higher first), never shown; 0 is the lowest.
