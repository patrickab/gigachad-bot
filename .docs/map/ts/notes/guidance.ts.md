# `ts/notes/guidance.ts`

The instruction texts for writers of notes and overviews and readers of notes, plus the owner's instructions file.

Callers embed these texts in tool descriptions and never restate them. The owner's repository-specific instructions live in the store, never in the checkout.

Consumes:
- resolveStore (ts/store.ts)
- MAX_LINE_CHARS (ts/module-map/module-lines.ts)
- `INSTRUCTIONS.md` in the store directory

Provides:
- NOTE_WRITER_GUIDANCE, OVERVIEW_WRITER_GUIDANCE, NOTE_READER_GUIDANCE
- readWriterInstructions, readWriterGuidance
- WRITER_INSTRUCTIONS_FILE_NAME, MAX_WRITER_INSTRUCTIONS_CHARACTERS (2000)

Invariants:
- Both writer texts share one summary/description wording; change it in plainSummaryLines only
- The instructions file is read only, never written; over the limit is refused with invalid_instructions, never cut
- The texts name no tool or function of any caller

## Directory

- [`ts/notes/`](../notes.md)

## Imports

- [`ts/module-map/module-lines.ts`](../module-map/module-lines.ts.md)
- [`ts/store.ts`](../store.ts.md)
- [`ts/types.ts`](../types.ts.md)

## Imported by

- [`ts/cli/guidance.ts`](../cli/guidance.ts.md)
- [`ts/index.ts`](../index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`readWriterGuidance`](#interface-readWriterGuidance) | function | ×2 | ×1 | What a note writer of this repository receives: NOTE_WRITER_GUIDANCE, then the repository's instructions when it has… | `ts/notes/guidance.ts:99-106` |
| [`NOTE_READER_GUIDANCE`](#interface-NOTE_READER_GUIDANCE) | constant | ×1 | ×0 | How to read file notes: their authority and what each state means. | `ts/notes/guidance.ts:70-76` |
| [`NOTE_WRITER_GUIDANCE`](#interface-NOTE_WRITER_GUIDANCE) | constant | ×1 | ×0 | How to write a file note: its reader, its parts, what belongs in it, and how writes and confirms are checked. | `ts/notes/guidance.ts:39-58` |
| [`OVERVIEW_WRITER_GUIDANCE`](#interface-OVERVIEW_WRITER_GUIDANCE) | constant | ×1 | ×0 | How to write a directory overview: its reader, its parts, and what it never holds. | `ts/notes/guidance.ts:61-67` |
| [`readWriterInstructions`](#interface-readWriterInstructions) | function | ×1 | ×0 | The repository's writer instructions, trimmed; null when it has none. | `ts/notes/guidance.ts:79-96` |
| [`MAX_WRITER_INSTRUCTIONS_CHARACTERS`](#interface-MAX_WRITER_INSTRUCTIONS_CHARACTERS) | constant | ×0 | ×0 |  | `ts/notes/guidance.ts:26` |
| [`WRITER_INSTRUCTIONS_FILE_NAME`](#interface-WRITER_INSTRUCTIONS_FILE_NAME) | constant | ×0 | ×0 | The owner's writer instructions, beside the logs of the repository's store. | `ts/notes/guidance.ts:25` |

<a id="interface-readWriterGuidance"></a>

**`readWriterGuidance`** · `ts/notes/guidance.ts:99-106` · function · ×2 files · ×1 uses

```ts
export async function readWriterGuidance(repositoryDir: string, options: Partial<StoreOptions> = {}): Promise<string>
```

What a note writer of this repository receives: NOTE_WRITER_GUIDANCE, then the repository's instructions when it has some.

<a id="interface-NOTE_READER_GUIDANCE"></a>

**`NOTE_READER_GUIDANCE`** · `ts/notes/guidance.ts:70-76` · constant · ×1 files · ×0 uses

```ts
export const NOTE_READER_GUIDANCE
```

How to read file notes: their authority and what each state means.

<a id="interface-NOTE_WRITER_GUIDANCE"></a>

**`NOTE_WRITER_GUIDANCE`** · `ts/notes/guidance.ts:39-58` · constant · ×1 files · ×0 uses

```ts
export const NOTE_WRITER_GUIDANCE
```

How to write a file note: its reader, its parts, what belongs in it, and how writes and confirms are checked.

<a id="interface-OVERVIEW_WRITER_GUIDANCE"></a>

**`OVERVIEW_WRITER_GUIDANCE`** · `ts/notes/guidance.ts:61-67` · constant · ×1 files · ×0 uses

```ts
export const OVERVIEW_WRITER_GUIDANCE
```

How to write a directory overview: its reader, its parts, and what it never holds.

<a id="interface-readWriterInstructions"></a>

**`readWriterInstructions`** · `ts/notes/guidance.ts:79-96` · function · ×1 files · ×0 uses

```ts
export async function readWriterInstructions(
  repositoryDir: string,
  options: Partial<StoreOptions> = {},
): Promise<string | null>
```

The repository's writer instructions, trimmed; null when it has none.

<a id="interface-MAX_WRITER_INSTRUCTIONS_CHARACTERS"></a>

**`MAX_WRITER_INSTRUCTIONS_CHARACTERS`** · `ts/notes/guidance.ts:26` · constant · ×0 files · ×0 uses

```ts
export const MAX_WRITER_INSTRUCTIONS_CHARACTERS
```

<a id="interface-WRITER_INSTRUCTIONS_FILE_NAME"></a>

**`WRITER_INSTRUCTIONS_FILE_NAME`** · `ts/notes/guidance.ts:25` · constant · ×0 files · ×0 uses

```ts
export const WRITER_INSTRUCTIONS_FILE_NAME
```

The owner's writer instructions, beside the logs of the repository's store.
