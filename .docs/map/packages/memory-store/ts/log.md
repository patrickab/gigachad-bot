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
| [`Log`](log/records.ts.md#interface-Log) | class | ×7 | ×18 |  | `packages/memory-store/ts/log/records.ts:293-638` |
| [`record`](log/records.ts.md#interface-record) | function | ×7 | ×9 |  | `packages/memory-store/ts/log/records.ts:117-134` |
| [`line`](log/records.ts.md#interface-line) | constant | ×6 | ×32 |  | `packages/memory-store/ts/log/records.ts:55` |
| [`Action`](log/records.ts.md#interface-Action) | type | ×5 | ×7 |  | `packages/memory-store/ts/log/records.ts:144` |
| [`Item`](log/records.ts.md#interface-Item) | type | ×5 | ×9 |  | `packages/memory-store/ts/log/records.ts:88` |
| [`text`](log/records.ts.md#interface-text) | constant | ×5 | ×13 |  | `packages/memory-store/ts/log/records.ts:56` |
| [`json`](log/records.ts.md#interface-json) | function | ×4 | ×9 | Any JSON value; `T` is not checked. A missing value is refused unless the field is nullable. | `packages/memory-store/ts/log/records.ts:69` |
| [`Change`](log/records.ts.md#interface-Change) | type | ×3 | ×4 |  | `packages/memory-store/ts/log/records.ts:640-645` |
| [`Field`](log/records.ts.md#interface-Field) | type | ×3 | ×7 |  | `packages/memory-store/ts/log/records.ts:19-30` |
| [`lines`](log/records.ts.md#interface-lines) | constant | ×2 | ×6 | A list of one-line strings. | `packages/memory-store/ts/log/records.ts:59-60` |
| [`LogView`](log/records.ts.md#interface-LogView) | type | ×1 | ×1 |  | `packages/memory-store/ts/log/records.ts:647-653` |
| [`RecordTool`](log/records.ts.md#interface-RecordTool) | type | ×1 | ×1 |  | `packages/memory-store/ts/log/records.ts:270-276` |
| [`RecordType`](log/records.ts.md#interface-RecordType) | type | ×1 | ×1 |  | `packages/memory-store/ts/log/records.ts:90-100` |
| [`RecordWrite`](log/records.ts.md#interface-RecordWrite) | type | ×1 | ×1 | An add or edit as a record's `validate` sees it; it is an edit when `items` holds `id`. | `packages/memory-store/ts/log/records.ts:104-113` |
| [`Role`](log/records.ts.md#interface-Role) | class | ×1 | ×1 |  | `packages/memory-store/ts/log/records.ts:733-799` |
| [`choice`](log/records.ts.md#interface-choice) | function | ×1 | ×6 |  | `packages/memory-store/ts/log/records.ts:63-66` |
| [`itemId`](log/records.ts.md#interface-itemId) | constant | ×1 | ×1 | The id of the record's item number `number`. | `packages/memory-store/ts/log/records.ts:667` |
| [`nextIdNumber`](log/records.ts.md#interface-nextIdNumber) | constant | ×1 | ×1 | The number in the id that a log holding `actions` gives its next add. | `packages/memory-store/ts/log/records.ts:664` |
| [`schema`](log/records.ts.md#interface-schema) | function | ×1 | ×2 | What one audience sees and may edit. | `packages/memory-store/ts/log/records.ts:192-259` |

**`Log`** · `packages/memory-store/ts/log/records.ts:293-638` · class · ×7 files · ×18 uses

```ts
export class Log<F extends Fields = Fields, S = unknown>
```

**`record`** · `packages/memory-store/ts/log/records.ts:117-134` · function · ×7 files · ×9 uses

```ts
export function record<F extends Fields>(name: string, definition: RecordDefinition<F>): RecordType<F>
```

**`line`** · `packages/memory-store/ts/log/records.ts:55` · constant · ×6 files · ×32 uses

```ts
export const line
```

**`Action`** · `packages/memory-store/ts/log/records.ts:144` · type · ×5 files · ×7 uses

```ts
export type Action
```

**`Item`** · `packages/memory-store/ts/log/records.ts:88` · type · ×5 files · ×9 uses

```ts
export type Item<F extends Fields = Fields>
```

**`text`** · `packages/memory-store/ts/log/records.ts:56` · constant · ×5 files · ×13 uses

```ts
export const text
```

**`json`** · `packages/memory-store/ts/log/records.ts:69` · function · ×4 files · ×9 uses

```ts
export function json<T = unknown>(options: FieldOptions & { nullable: true }): Field<T | null>
```

Any JSON value; `T` is not checked. A missing value is refused unless the field is nullable.

**`Change`** · `packages/memory-store/ts/log/records.ts:640-645` · type · ×3 files · ×4 uses

```ts
export type Change<F extends Fields = Fields>
```

**`Field`** · `packages/memory-store/ts/log/records.ts:19-30` · type · ×3 files · ×7 uses

```ts
export type Field<Value = unknown>
```

**`lines`** · `packages/memory-store/ts/log/records.ts:59-60` · constant · ×2 files · ×6 uses

```ts
export const lines
```

A list of one-line strings.

**`LogView`** · `packages/memory-store/ts/log/records.ts:647-653` · type · ×1 files · ×1 uses

```ts
export type LogView<F extends Fields = Fields, S = unknown>
```

**`RecordTool`** · `packages/memory-store/ts/log/records.ts:270-276` · type · ×1 files · ×1 uses

```ts
export type RecordTool
```

**`RecordType`** · `packages/memory-store/ts/log/records.ts:90-100` · type · ×1 files · ×1 uses

```ts
export type RecordType<F extends Fields = Fields>
```

**`RecordWrite`** · `packages/memory-store/ts/log/records.ts:104-113` · type · ×1 files · ×1 uses

```ts
export type RecordWrite<F extends Fields = Fields>
```

An add or edit as a record's `validate` sees it; it is an edit when `items` holds `id`.

**`Role`** · `packages/memory-store/ts/log/records.ts:733-799` · class · ×1 files · ×1 uses

```ts
export class Role
```

**`choice`** · `packages/memory-store/ts/log/records.ts:63-66` · function · ×1 files · ×6 uses

```ts
export function choice<const Options extends readonly string[], O extends FieldOptions = {}>(options: Options, fieldOptions = {} as O): Field<Typed<Options[number], O>>
```

**`itemId`** · `packages/memory-store/ts/log/records.ts:667` · constant · ×1 files · ×1 uses

```ts
export const itemId
```

The id of the record's item number `number`.

**`nextIdNumber`** · `packages/memory-store/ts/log/records.ts:664` · constant · ×1 files · ×1 uses

```ts
export const nextIdNumber
```

The number in the id that a log holding `actions` gives its next add.

**`schema`** · `packages/memory-store/ts/log/records.ts:192-259` · function · ×1 files · ×2 uses

```ts
export function schema(options: SchemaOptions): BoundSchema
```

What one audience sees and may edit.
