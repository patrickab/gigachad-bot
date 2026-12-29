# `packages/memory-store/ts/repo_map/notes/guidance.ts`

The instruction texts that tell agents how to write and read file notes and directory overviews.

Callers embed these texts in the descriptions of the tools agents use on the map, so note and overview writers there follow the same rules. A repository's owner can add instructions of their own, which are appended to the note-writing text.

Consumes:
- The owner's optional INSTRUCTIONS.md in the repository's store directory, which lies under the memory-store root, outside the checkout
- The map's line cut, printed in the texts as the length limit of a summary
- The overview writer's text limit, printed in the overview guidance as the length limit of a description

Provides:
- Separate guidance for note writers, overview writers and note readers
- Reader guidance that says how far to trust the map: a stale page was written for other code, an unmarked overview was not compared by code, a rule without a named source is unproven
- The note-writer guidance with the owner's instructions appended when there are some

Invariants:
- Notes and overviews share one wording for their reader, summary and description rules and one for the rules that keep a sentence true: change it there, not in one text
- A rule on truth must be usable by a writer that sees only its own files, without a search of the repository
- The texts name no tool or function of a caller; callers embed them and do not restate them
- This file reads the owner's instructions file and does not write, move or delete it

Facts:
- The demand that a rule in a page names the file that states or enforces it is in the overview guidance only
- Owner instructions over 2,000 characters after trimming fail with invalid_instructions instead of being cut
- The owner's instructions are appended to the note guidance, not to the overview guidance
- A missing or blank instructions file counts as no instructions

## Directory

- [`packages/memory-store/ts/repo_map/notes/`](../notes.md)

## Imports

- [`packages/memory-store/ts/plugin-kit.ts`](../../plugin-kit.ts.md)
- [`packages/memory-store/ts/repo_map/module-map/module-lines.ts`](../module-map/module-lines.ts.md)
- [`packages/memory-store/ts/repo_map/pages/page.ts`](../pages/page.ts.md)
- [`packages/memory-store/ts/repo_map/store.ts`](../store.ts.md)
- [`packages/memory-store/ts/repo_map/types.ts`](../types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/cli/guidance.ts`](../cli/guidance.ts.md)
- [`packages/memory-store/ts/repo_map/index.ts`](../index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`NOTE_READER_GUIDANCE`](#interface-NOTE_READER_GUIDANCE) | constant | ×1 | ×0 |  | `packages/memory-store/ts/repo_map/notes/guidance.ts:61-69` |
| [`NOTE_WRITER_GUIDANCE`](#interface-NOTE_WRITER_GUIDANCE) | constant | ×1 | ×0 |  | `packages/memory-store/ts/repo_map/notes/guidance.ts:29-47` |
| [`OVERVIEW_WRITER_GUIDANCE`](#interface-OVERVIEW_WRITER_GUIDANCE) | constant | ×1 | ×0 |  | `packages/memory-store/ts/repo_map/notes/guidance.ts:49-59` |
| [`readWriterGuidance`](#interface-readWriterGuidance) | function | ×1 | ×1 | What a note writer of this repository receives: the general rules, then the owner's instructions. | `packages/memory-store/ts/repo_map/notes/guidance.ts:92-99` |
| [`readWriterInstructions`](#interface-readWriterInstructions) | function | ×1 | ×0 | The repository's writer instructions, null when it has none; throws `invalid_instructions` for a text over the limit. | `packages/memory-store/ts/repo_map/notes/guidance.ts:72-89` |
| [`MAX_WRITER_INSTRUCTIONS_CHARACTERS`](#interface-MAX_WRITER_INSTRUCTIONS_CHARACTERS) | constant | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/notes/guidance.ts:12` |
| [`WRITER_INSTRUCTIONS_FILE_NAME`](#interface-WRITER_INSTRUCTIONS_FILE_NAME) | constant | ×0 | ×0 | The owner's writer instructions, in the directory of the repository's store. | `packages/memory-store/ts/repo_map/notes/guidance.ts:11` |

<a id="interface-NOTE_READER_GUIDANCE"></a>

**`NOTE_READER_GUIDANCE`** · `packages/memory-store/ts/repo_map/notes/guidance.ts:61-69` · constant · ×1 files · ×0 uses

```ts
export const NOTE_READER_GUIDANCE
```

<a id="interface-NOTE_WRITER_GUIDANCE"></a>

**`NOTE_WRITER_GUIDANCE`** · `packages/memory-store/ts/repo_map/notes/guidance.ts:29-47` · constant · ×1 files · ×0 uses

```ts
export const NOTE_WRITER_GUIDANCE
```

<a id="interface-OVERVIEW_WRITER_GUIDANCE"></a>

**`OVERVIEW_WRITER_GUIDANCE`** · `packages/memory-store/ts/repo_map/notes/guidance.ts:49-59` · constant · ×1 files · ×0 uses

```ts
export const OVERVIEW_WRITER_GUIDANCE
```

<a id="interface-readWriterGuidance"></a>

**`readWriterGuidance`** · `packages/memory-store/ts/repo_map/notes/guidance.ts:92-99` · function · ×1 files · ×1 uses

```ts
export async function readWriterGuidance(repositoryDir: string, options: Partial<StoreOptions> = {}): Promise<string>
```

What a note writer of this repository receives: the general rules, then the owner's instructions.

<a id="interface-readWriterInstructions"></a>

**`readWriterInstructions`** · `packages/memory-store/ts/repo_map/notes/guidance.ts:72-89` · function · ×1 files · ×0 uses

```ts
export async function readWriterInstructions(
  repositoryDir: string,
  options: Partial<StoreOptions> = {},
): Promise<string | null>
```

The repository's writer instructions, null when it has none; throws `invalid_instructions` for a text over the limit.

<a id="interface-MAX_WRITER_INSTRUCTIONS_CHARACTERS"></a>

**`MAX_WRITER_INSTRUCTIONS_CHARACTERS`** · `packages/memory-store/ts/repo_map/notes/guidance.ts:12` · constant · ×0 files · ×0 uses

```ts
export const MAX_WRITER_INSTRUCTIONS_CHARACTERS
```

<a id="interface-WRITER_INSTRUCTIONS_FILE_NAME"></a>

**`WRITER_INSTRUCTIONS_FILE_NAME`** · `packages/memory-store/ts/repo_map/notes/guidance.ts:11` · constant · ×0 files · ×0 uses

```ts
export const WRITER_INSTRUCTIONS_FILE_NAME
```

The owner's writer instructions, in the directory of the repository's store.
