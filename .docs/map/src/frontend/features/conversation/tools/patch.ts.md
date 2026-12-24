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
- A single non-empty line that does not fit the format makes the whole display diff parse as null; empty lines are skipped

## Directory

- [`src/frontend/features/conversation/tools/`](../tools.md)

## Imports

- [`src/frontend/lib/diff.ts`](../../../lib/diff.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/conversation/tools/ToolCallRow.tsx`](ToolCallRow.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`diffStats`](#interface-diffStats) | function | ×1 | ×1 | How many lines a diff adds and removes. | `src/frontend/features/conversation/tools/patch.ts:48-51` |
| [`editPreview`](#interface-editPreview) | function | ×1 | ×1 | What an edit call's arguments (`edits: [{ oldText, newText }]`, or one pair directly) replace, without line numbers:… | `src/frontend/features/conversation/tools/patch.ts:57-70` |
| [`parseToolDiff`](#interface-parseToolDiff) | function | ×1 | ×1 | The files of a tool's diff text, a unified patch or Pi's display diff; null when it is neither. | `src/frontend/features/conversation/tools/patch.ts:6-9` |
| [`parsePiDisplayDiff`](#interface-parsePiDisplayDiff) | function | ×0 | ×0 | Pi's display diff (`details.diff` of the `edit` tool), null when the text is not one. | `src/frontend/features/conversation/tools/patch.ts:21-45` |

<a id="interface-diffStats"></a>

**`diffStats`** · `src/frontend/features/conversation/tools/patch.ts:48-51` · function · ×1 files · ×1 uses

```ts
export function diffStats(files: readonly PatchFile[]): { added: number; removed: number }
```

How many lines a diff adds and removes.

<a id="interface-editPreview"></a>

**`editPreview`** · `src/frontend/features/conversation/tools/patch.ts:57-70` · function · ×1 files · ×1 uses

```ts
export function editPreview(input: Record<string, unknown>): PatchFile[] | null
```

What an edit call's arguments (`edits: [{ oldText, newText }]`, or one pair directly) replace, without line numbers:
shown while the call is written, and for a result without a diff. Null while no text is there yet.

<a id="interface-parseToolDiff"></a>

**`parseToolDiff`** · `src/frontend/features/conversation/tools/patch.ts:6-9` · function · ×1 files · ×1 uses

```ts
export function parseToolDiff(text: string): PatchFile[] | null
```

The files of a tool's diff text, a unified patch or Pi's display diff; null when it is neither.

<a id="interface-parsePiDisplayDiff"></a>

**`parsePiDisplayDiff`** · `src/frontend/features/conversation/tools/patch.ts:21-45` · function · ×0 files · ×0 uses

```ts
export function parsePiDisplayDiff(text: string): PatchFile[] | null
```

Pi's display diff (`details.diff` of the `edit` tool), null when the text is not one.

- Lines are `<+|-| ><padded line number> <text>`, a skipped gap is ` <padding> ...`
- Context lines carry the old line number only, the new one is derived from the running offset
