# `src/frontend/lib/diff.ts`

Parses unified patches into numbered lines for every diff view, inline or side by side

Consumes:
- Unified patch text, with or without file headers

Provides:
- The files of a patch with old and new line numbers per line
- Rows for a side-by-side view that pair removed lines with the added lines after them

Invariants:
- It is the only parser of unified patch lines; the tool-call view parses Pi's own display diff itself and colours text that is neither line by line

Facts:
- A removed line starting with two dashes and a space is read as a file header when an added line starting with two pluses and a space follows it
- Lines before a file's first hunk are dropped, so renames and mode changes without a hunk do not appear
- A hunk list without headers gives one file without paths

## Directory

- [`src/frontend/lib/`](../lib.md)

## Imported by

- [`src/frontend/features/conversation/tools/DiffView.tsx`](../features/conversation/tools/DiffView.tsx.md)
- [`src/frontend/features/conversation/tools/patch.ts`](../features/conversation/tools/patch.ts.md)
- [`src/frontend/features/editor/diff/FileSection.tsx`](../features/editor/diff/FileSection.tsx.md)
- [`src/frontend/features/editor/diff/branchPatch.ts`](../features/editor/diff/branchPatch.ts.md)
- [`src/frontend/features/editor/diff/review.ts`](../features/editor/diff/review.ts.md)
- [`src/frontend/features/editor/diff/useRootDiff.ts`](../features/editor/diff/useRootDiff.ts.md)
- [`src/frontend/features/mobile/review/DiffView.tsx`](../features/mobile/review/DiffView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PatchLine`](#interface-PatchLine) | interface | ×6 | ×18 |  | `src/frontend/lib/diff.ts:3-8` |
| [`PatchFile`](#interface-PatchFile) | interface | ×2 | ×6 | One file of a unified patch; its paths are absent for a bare hunk list. | `src/frontend/lib/diff.ts:11-15` |
| [`parsePatch`](#interface-parsePatch) | function | ×2 | ×2 | The lines of all files of a unified patch in order, without file headers. | `src/frontend/lib/diff.ts:65-67` |
| [`parsePatchFiles`](#interface-parsePatchFiles) | function | ×1 | ×1 | The files of a unified patch. Lines outside hunks are dropped, `\ No newline at end of file` becomes a `note`. | `src/frontend/lib/diff.ts:24-62` |
| [`toSplitRows`](#interface-toSplitRows) | function | ×1 | ×1 | Pairs each run of removed lines with the added run after it; context lines appear on both sides. | `src/frontend/lib/diff.ts:73-89` |

<a id="interface-PatchLine"></a>

**`PatchLine`** · `src/frontend/lib/diff.ts:3-8` · interface · ×6 files · ×18 uses

```ts
export interface PatchLine
```

<a id="interface-PatchFile"></a>

**`PatchFile`** · `src/frontend/lib/diff.ts:11-15` · interface · ×2 files · ×6 uses

```ts
export interface PatchFile
```

One file of a unified patch; its paths are absent for a bare hunk list.

<a id="interface-parsePatch"></a>

**`parsePatch`** · `src/frontend/lib/diff.ts:65-67` · function · ×2 files · ×2 uses

```ts
export function parsePatch(patch: string): PatchLine[]
```

The lines of all files of a unified patch in order, without file headers.

<a id="interface-parsePatchFiles"></a>

**`parsePatchFiles`** · `src/frontend/lib/diff.ts:24-62` · function · ×1 files · ×1 uses

```ts
export function parsePatchFiles(patch: string): PatchFile[]
```

The files of a unified patch. Lines outside hunks are dropped, `\ No newline at end of file` becomes a `note`.

<a id="interface-toSplitRows"></a>

**`toSplitRows`** · `src/frontend/lib/diff.ts:73-89` · function · ×1 files · ×1 uses

```ts
export function toSplitRows(lines: PatchLine[]): SplitRow[]
```

Pairs each run of removed lines with the added run after it; context lines appear on both sides.
