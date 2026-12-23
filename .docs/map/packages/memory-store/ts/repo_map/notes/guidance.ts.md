# `packages/memory-store/ts/repo_map/notes/guidance.ts`

The texts that tell writers of file notes and directory overviews, and readers of notes, how to use them, for tool…

## Directory

- [`packages/memory-store/ts/repo_map/notes/`](../notes.md)

## Imports

- [`packages/memory-store/ts/plugin-kit.ts`](../../plugin-kit.ts.md)
- [`packages/memory-store/ts/repo_map/module-map/module-lines.ts`](../module-map/module-lines.ts.md)
- [`packages/memory-store/ts/repo_map/store.ts`](../store.ts.md)
- [`packages/memory-store/ts/repo_map/types.ts`](../types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/cli/guidance.ts`](../cli/guidance.ts.md)
- [`packages/memory-store/ts/repo_map/index.ts`](../index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`readWriterGuidance`](#interface-readWriterGuidance) | function | ×2 | ×1 | What a note writer of this repository receives: NOTE_WRITER_GUIDANCE, then the repository's instructions when it has… | `packages/memory-store/ts/repo_map/notes/guidance.ts:108-115` |
| [`NOTE_READER_GUIDANCE`](#interface-NOTE_READER_GUIDANCE) | constant | ×1 | ×0 | How to read file notes: their authority and what each state means. | `packages/memory-store/ts/repo_map/notes/guidance.ts:79-85` |
| [`NOTE_WRITER_GUIDANCE`](#interface-NOTE_WRITER_GUIDANCE) | constant | ×1 | ×0 | How to write a file note: its reader, its parts, what belongs in it, and how writes and confirms are checked. | `packages/memory-store/ts/repo_map/notes/guidance.ts:43-63` |
| [`OVERVIEW_WRITER_GUIDANCE`](#interface-OVERVIEW_WRITER_GUIDANCE) | constant | ×1 | ×0 | How to write a directory overview: its reader, its parts, and what it never holds. | `packages/memory-store/ts/repo_map/notes/guidance.ts:66-76` |
| [`readWriterInstructions`](#interface-readWriterInstructions) | function | ×1 | ×0 | The repository's writer instructions, trimmed; null when it has none. | `packages/memory-store/ts/repo_map/notes/guidance.ts:88-105` |
| [`MAX_WRITER_INSTRUCTIONS_CHARACTERS`](#interface-MAX_WRITER_INSTRUCTIONS_CHARACTERS) | constant | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/notes/guidance.ts:26` |
| [`WRITER_INSTRUCTIONS_FILE_NAME`](#interface-WRITER_INSTRUCTIONS_FILE_NAME) | constant | ×0 | ×0 | The owner's writer instructions, beside the logs of the repository's store. | `packages/memory-store/ts/repo_map/notes/guidance.ts:25` |

<a id="interface-readWriterGuidance"></a>

**`readWriterGuidance`** · `packages/memory-store/ts/repo_map/notes/guidance.ts:108-115` · function · ×2 files · ×1 uses

```ts
export async function readWriterGuidance(repositoryDir: string, options: Partial<StoreOptions> = {}): Promise<string>
```

What a note writer of this repository receives: NOTE_WRITER_GUIDANCE, then the repository's instructions when it has some.

<a id="interface-NOTE_READER_GUIDANCE"></a>

**`NOTE_READER_GUIDANCE`** · `packages/memory-store/ts/repo_map/notes/guidance.ts:79-85` · constant · ×1 files · ×0 uses

```ts
export const NOTE_READER_GUIDANCE
```

How to read file notes: their authority and what each state means.

<a id="interface-NOTE_WRITER_GUIDANCE"></a>

**`NOTE_WRITER_GUIDANCE`** · `packages/memory-store/ts/repo_map/notes/guidance.ts:43-63` · constant · ×1 files · ×0 uses

```ts
export const NOTE_WRITER_GUIDANCE
```

How to write a file note: its reader, its parts, what belongs in it, and how writes and confirms are checked.

<a id="interface-OVERVIEW_WRITER_GUIDANCE"></a>

**`OVERVIEW_WRITER_GUIDANCE`** · `packages/memory-store/ts/repo_map/notes/guidance.ts:66-76` · constant · ×1 files · ×0 uses

```ts
export const OVERVIEW_WRITER_GUIDANCE
```

How to write a directory overview: its reader, its parts, and what it never holds.

<a id="interface-readWriterInstructions"></a>

**`readWriterInstructions`** · `packages/memory-store/ts/repo_map/notes/guidance.ts:88-105` · function · ×1 files · ×0 uses

```ts
export async function readWriterInstructions(
  repositoryDir: string,
  options: Partial<StoreOptions> = {},
): Promise<string | null>
```

The repository's writer instructions, trimmed; null when it has none.

<a id="interface-MAX_WRITER_INSTRUCTIONS_CHARACTERS"></a>

**`MAX_WRITER_INSTRUCTIONS_CHARACTERS`** · `packages/memory-store/ts/repo_map/notes/guidance.ts:26` · constant · ×0 files · ×0 uses

```ts
export const MAX_WRITER_INSTRUCTIONS_CHARACTERS
```

<a id="interface-WRITER_INSTRUCTIONS_FILE_NAME"></a>

**`WRITER_INSTRUCTIONS_FILE_NAME`** · `packages/memory-store/ts/repo_map/notes/guidance.ts:25` · constant · ×0 files · ×0 uses

```ts
export const WRITER_INSTRUCTIONS_FILE_NAME
```

The owner's writer instructions, beside the logs of the repository's store.
