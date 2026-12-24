# `src/frontend/features/conversation/tools/patch.ts`

Parses diff text from tool results into paired left and right lines for the side-by-side diff view.

Consumes:
- The app's shared unified patch parser
- The display diff of Pi's edit tool: a marker, a padded line number and the text on each line, with " ..." for a skipped gap

Provides:
- The same split rows for both formats, or null when the text is not in that format, so the caller can try the next one

Invariants:
- A run of removed and added lines is paired by position and must be flushed before a context line, a hunk or the end of the file

Facts:
- Pi's context lines carry the old line number only; the new one is derived from the additions and removals so far
- A single line that does not fit the format makes the whole display diff parse as null

## Directory

- [`src/frontend/features/conversation/tools/`](../tools.md)

## Imports

- [`src/frontend/lib/diff.ts`](../../../lib/diff.ts.md)

## Imported by

- [`src/frontend/features/conversation/tools/DiffView.tsx`](DiffView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SplitDiffCell`](#interface-SplitDiffCell) | interface | ×1 | ×2 |  | `src/frontend/features/conversation/tools/patch.ts:6` |
| [`parsePiDisplayDiff`](#interface-parsePiDisplayDiff) | function | ×1 | ×1 | Split view of Pi's display diff (`details.diff` of the `edit` tool), null when the text is not one. | `src/frontend/features/conversation/tools/patch.ts:73-99` |
| [`parseUnifiedPatch`](#interface-parseUnifiedPatch) | function | ×1 | ×1 | Split view of a unified patch (`--- a`, `+++ b`, `@@ -1,2 +1,3 @@`) parsed by `lib/diff.ts`, null when the text is no… | `src/frontend/features/conversation/tools/patch.ts:52-65` |
| [`SplitDiffCellType`](#interface-SplitDiffCellType) | type | ×0 | ×0 |  | `src/frontend/features/conversation/tools/patch.ts:4` |
| [`SplitDiffFile`](#interface-SplitDiffFile) | interface | ×0 | ×0 |  | `src/frontend/features/conversation/tools/patch.ts:12` |
| [`SplitDiffRow`](#interface-SplitDiffRow) | type | ×0 | ×0 |  | `src/frontend/features/conversation/tools/patch.ts:8-10` |

<a id="interface-SplitDiffCell"></a>

**`SplitDiffCell`** · `src/frontend/features/conversation/tools/patch.ts:6` · interface · ×1 files · ×2 uses

```ts
export interface SplitDiffCell
```

<a id="interface-parsePiDisplayDiff"></a>

**`parsePiDisplayDiff`** · `src/frontend/features/conversation/tools/patch.ts:73-99` · function · ×1 files · ×1 uses

```ts
export function parsePiDisplayDiff(text: string): SplitDiffFile[] | null
```

Split view of Pi's display diff (`details.diff` of the `edit` tool), null when the text is not one.

- Lines are `<+|-| ><padded line number> <text>`, a skipped gap is ` <padding> ...`
- Context lines carry the old line number only, the new one is derived from the running offset

<a id="interface-parseUnifiedPatch"></a>

**`parseUnifiedPatch`** · `src/frontend/features/conversation/tools/patch.ts:52-65` · function · ×1 files · ×1 uses

```ts
export function parseUnifiedPatch(text: string): SplitDiffFile[] | null
```

Split view of a unified patch (`--- a`, `+++ b`, `@@ -1,2 +1,3 @@`) parsed by `lib/diff.ts`, null when the text is no unified patch.

<a id="interface-SplitDiffCellType"></a>

**`SplitDiffCellType`** · `src/frontend/features/conversation/tools/patch.ts:4` · type · ×0 files · ×0 uses

```ts
export type SplitDiffCellType
```

<a id="interface-SplitDiffFile"></a>

**`SplitDiffFile`** · `src/frontend/features/conversation/tools/patch.ts:12` · interface · ×0 files · ×0 uses

```ts
export interface SplitDiffFile
```

<a id="interface-SplitDiffRow"></a>

**`SplitDiffRow`** · `src/frontend/features/conversation/tools/patch.ts:8-10` · type · ×0 files · ×0 uses

```ts
export type SplitDiffRow
```
