# `packages/agent-factory/src/task/diff-pages.ts`

Splits a diff or other long text into numbered parts small enough for one tool answer to an agent.

Pi cuts the middle out of any MCP tool answer over 20 KB, so answers stay below that and the last line names the call for the rest.

Consumes:
- A `git diff` patch with its changed paths, any text, or a list of named text blocks
- The git layer's split of a patch into its per-file sections

Provides:
- A diff page, narrowed to paths if asked, whose first part lists the changed files with line counts and parts
- A text page; a text that fits is answered unchanged
- A page of named blocks, whose first part of a long answer states the size of the whole, the part count and, with several blocks, the largest ones
- A part that does not exist is refused as `invalid`

Invariants:
- An answer stays below 18,000 bytes and the parts together hold the whole patch
- A file stays whole when it fits a part, else it is split at hunks, then lines, and a single line only when it alone is too long

Facts:
- Part numbers hold only while the call's other parameters stay the same
- The file list is capped at 6,000 bytes; files beyond it are named by the parts that hold them
- A changed path without a patch section is marked as not in the patch

## Directory

- [`packages/agent-factory/src/task/`](../task.md)

## Imports

- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-tasks.ts`](../actions/actions-tasks.ts.md)
- [`packages/agent-factory/src/actions/map-tools.ts`](../actions/map-tools.ts.md)
- [`packages/agent-factory/src/task/reviewer.ts`](reviewer.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`diffPage`](#interface-diffPage) | function | ×2 | ×2 | Part `part` (default 1) of the diff, or of its `paths`. Part 1 starts with the changed files; every part but the last… | `packages/agent-factory/src/task/diff-pages.ts:142-158` |
| [`ANSWER_MAX_BYTES`](#interface-ANSWER_MAX_BYTES) | constant | ×1 | ×1 | What one tool answer may hold, with room for the lines around it. | `packages/agent-factory/src/task/diff-pages.ts:13` |
| [`AnswerBlock`](#interface-AnswerBlock) | type | ×1 | ×2 | One of the texts an answer is made of, with the name its reader knows it by. | `packages/agent-factory/src/task/diff-pages.ts:178` |
| [`blocksPage`](#interface-blocksPage) | function | ×1 | ×1 | `textPage` of `blocks` one after the other; the first part of a long answer starts with its size and its largest blocks. | `packages/agent-factory/src/task/diff-pages.ts:191-197` |
| [`textPage`](#interface-textPage) | function | ×1 | ×1 | Part `part` (default 1) of `text`, cut at its lines; a text that fits is answered as it is. `invalid` for a part it… | `packages/agent-factory/src/task/diff-pages.ts:173-175` |

<a id="interface-diffPage"></a>

**`diffPage`** · `packages/agent-factory/src/task/diff-pages.ts:142-158` · function · ×2 files · ×2 uses

```ts
export function diffPage(diff: { paths: readonly string[]; patch: string }, { paths, part = 1 }: { paths?: readonly string[]; part?: number }): string
```

Part `part` (default 1) of the diff, or of its `paths`. Part 1 starts with the changed files; every part but the last
ends with the call for the next. `invalid` for a part the diff does not have.

<a id="interface-ANSWER_MAX_BYTES"></a>

**`ANSWER_MAX_BYTES`** · `packages/agent-factory/src/task/diff-pages.ts:13` · constant · ×1 files · ×1 uses

```ts
export const ANSWER_MAX_BYTES
```

What one tool answer may hold, with room for the lines around it.

<a id="interface-AnswerBlock"></a>

**`AnswerBlock`** · `packages/agent-factory/src/task/diff-pages.ts:178` · type · ×1 files · ×2 uses

```ts
export type AnswerBlock
```

One of the texts an answer is made of, with the name its reader knows it by.

<a id="interface-blocksPage"></a>

**`blocksPage`** · `packages/agent-factory/src/task/diff-pages.ts:191-197` · function · ×1 files · ×1 uses

```ts
export function blocksPage(blocks: readonly AnswerBlock[], part = 1): string
```

`textPage` of `blocks` one after the other; the first part of a long answer starts with its size and its largest blocks.

<a id="interface-textPage"></a>

**`textPage`** · `packages/agent-factory/src/task/diff-pages.ts:173-175` · function · ×1 files · ×1 uses

```ts
export function textPage(text: string, part = 1, param = "part"): string
```

Part `part` (default 1) of `text`, cut at its lines; a text that fits is answered as it is. `invalid` for a part it does not have. `param`: the call's parameter for it.
