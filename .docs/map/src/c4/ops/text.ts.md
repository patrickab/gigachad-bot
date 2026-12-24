# `src/c4/ops/text.ts`

Text helpers for editing diagram source: applying edits, indentation, quoting and block building.

Provides:
- Application of a set of offset-based edits to the sources, creating files that do not exist yet
- Quoting and description literals in LikeC4 syntax
- Deletion spans widened to whole lines when nothing else shares them

Invariants:
- All edits in one call hold offsets into the same original text
- Edits in one file must not overlap; overlapping ones throw

Facts:
- Insertions at the same offset come out in request order
- An insertion at the start of a replaced span must precede that replacement in the list, or it is taken for an overlap
- Titles are collapsed to one line because LikeC4 rejects newlines in them
- A multi-line description loses blank lines and indentation, and a triple quote in it is shortened to two

## Directory

- [`src/c4/ops/`](../ops.md)

## Imports

- [`src/c4/ops/operation.ts`](operation.ts.md)
- [`src/c4/workspace.ts`](../workspace.ts.md)

## Imported by

- [`src/c4/ops/apply.ts`](apply.ts.md)
- [`src/c4/ops/context.ts`](context.ts.md)
- [`src/c4/ops/operation.ts`](operation.ts.md)
- [`src/c4/ops/plan-delete.ts`](plan-delete.ts.md)
- [`src/c4/ops/plan-elements.ts`](plan-elements.ts.md)
- [`src/c4/ops/plan-files.ts`](plan-files.ts.md)
- [`src/c4/ops/plan-move.ts`](plan-move.ts.md)
- [`src/c4/ops/plan-views.ts`](plan-views.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TextEdit`](#interface-TextEdit) | interface | ×7 | ×17 |  | `src/c4/ops/text.ts:11-13` |
| [`INDENT_UNIT`](#interface-INDENT_UNIT) | constant | ×3 | ×11 |  | `src/c4/ops/text.ts:15` |
| [`indentAt`](#interface-indentAt) | constant | ×3 | ×6 |  | `src/c4/ops/text.ts:23` |
| [`insertAt`](#interface-insertAt) | constant | ×3 | ×10 | A zero-width insertion of `text` at offset `at`. | `src/c4/ops/text.ts:18` |
| [`appendBlockAtEof`](#interface-appendBlockAtEof) | function | ×2 | ×2 | Appends `block(keyword, lines)` to `file` (whose source is `text`), after `gap` blank lines when the file has text. | `src/c4/ops/text.ts:31-34` |
| [`applyEdits`](#interface-applyEdits) | function | ×2 | ×2 |  | `src/c4/ops/text.ts:63-81` |
| [`quote`](#interface-quote) | constant | ×2 | ×10 |  | `src/c4/ops/text.ts:20` |
| [`requireTitle`](#interface-requireTitle) | function | ×2 | ×5 | The single-line title of a create or rename operation; an empty one fails with `message`. | `src/c4/ops/text.ts:49-53` |
| [`wholeLines`](#interface-wholeLines) | function | ×2 | ×2 | Widens a span to its full lines when nothing else shares them, so deletions leave no blank line. | `src/c4/ops/text.ts:37-43` |
| [`Span`](#interface-Span) | interface | ×1 | ×3 |  | `src/c4/ops/text.ts:5-9` |
| [`block`](#interface-block) | constant | ×1 | ×4 | A top-level `keyword { }` block holding `lines` (relative indentation), ending in a newline. | `src/c4/ops/text.ts:28` |
| [`descriptionValue`](#interface-descriptionValue) | function | ×1 | ×3 | One line stays a quoted string; several become a dedented ''' block, one bullet per line. | `src/c4/ops/text.ts:56-61` |
| [`indented`](#interface-indented) | constant | ×1 | ×2 | `lines` (relative indentation, "" for blank) joined, each prefixed with `indent`. | `src/c4/ops/text.ts:25` |
| [`lineStart`](#interface-lineStart) | constant | ×1 | ×1 |  | `src/c4/ops/text.ts:22` |
| [`singleLine`](#interface-singleLine) | constant | ×1 | ×1 | LikeC4 derives view titles from element titles and rejects newlines in them. | `src/c4/ops/text.ts:46` |

<a id="interface-TextEdit"></a>

**`TextEdit`** · `src/c4/ops/text.ts:11-13` · interface · ×7 files · ×17 uses

```ts
export interface TextEdit extends Span
```

<a id="interface-INDENT_UNIT"></a>

**`INDENT_UNIT`** · `src/c4/ops/text.ts:15` · constant · ×3 files · ×11 uses

```ts
export const INDENT_UNIT
```

<a id="interface-indentAt"></a>

**`indentAt`** · `src/c4/ops/text.ts:23` · constant · ×3 files · ×6 uses

```ts
export const indentAt
```

<a id="interface-insertAt"></a>

**`insertAt`** · `src/c4/ops/text.ts:18` · constant · ×3 files · ×10 uses

```ts
export const insertAt
```

A zero-width insertion of `text` at offset `at`.

<a id="interface-appendBlockAtEof"></a>

**`appendBlockAtEof`** · `src/c4/ops/text.ts:31-34` · function · ×2 files · ×2 uses

```ts
export function appendBlockAtEof(file: string, text: string, keyword: string, lines: string[], gap: number): TextEdit
```

Appends `block(keyword, lines)` to `file` (whose source is `text`), after `gap` blank lines when the file has text.

<a id="interface-applyEdits"></a>

**`applyEdits`** · `src/c4/ops/text.ts:63-81` · function · ×2 files · ×2 uses

```ts
export function applyEdits(sources: Sources, edits: TextEdit[]): Sources
```

<a id="interface-quote"></a>

**`quote`** · `src/c4/ops/text.ts:20` · constant · ×2 files · ×10 uses

```ts
export const quote
```

<a id="interface-requireTitle"></a>

**`requireTitle`** · `src/c4/ops/text.ts:49-53` · function · ×2 files · ×5 uses

```ts
export function requireTitle(value: string, message: string): string
```

The single-line title of a create or rename operation; an empty one fails with `message`.

<a id="interface-wholeLines"></a>

**`wholeLines`** · `src/c4/ops/text.ts:37-43` · function · ×2 files · ×2 uses

```ts
export function wholeLines(text: string, start: number, end: number): [number, number]
```

Widens a span to its full lines when nothing else shares them, so deletions leave no blank line.

<a id="interface-Span"></a>

**`Span`** · `src/c4/ops/text.ts:5-9` · interface · ×1 files · ×3 uses

```ts
export interface Span
```

<a id="interface-block"></a>

**`block`** · `src/c4/ops/text.ts:28` · constant · ×1 files · ×4 uses

```ts
export const block
```

A top-level `keyword { }` block holding `lines` (relative indentation), ending in a newline.

<a id="interface-descriptionValue"></a>

**`descriptionValue`** · `src/c4/ops/text.ts:56-61` · function · ×1 files · ×3 uses

```ts
export function descriptionValue(description: string, indent: string): string
```

One line stays a quoted string; several become a dedented ''' block, one bullet per line.

<a id="interface-indented"></a>

**`indented`** · `src/c4/ops/text.ts:25` · constant · ×1 files · ×2 uses

```ts
export const indented
```

`lines` (relative indentation, "" for blank) joined, each prefixed with `indent`.

<a id="interface-lineStart"></a>

**`lineStart`** · `src/c4/ops/text.ts:22` · constant · ×1 files · ×1 uses

```ts
export const lineStart
```

<a id="interface-singleLine"></a>

**`singleLine`** · `src/c4/ops/text.ts:46` · constant · ×1 files · ×1 uses

```ts
export const singleLine
```

LikeC4 derives view titles from element titles and rejects newlines in them.
