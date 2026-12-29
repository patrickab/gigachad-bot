# `packages/agent-factory/src/task/diff-pages.ts`

Splits a diff or other long text into numbered parts small enough for one tool answer to an agent.

Pi cuts the middle out of any MCP tool answer over 20 KB, so answers stay below that and the last line names the call for the rest.

Consumes:
- A `git diff` patch with its changed paths, or any text

Provides:
- A diff page, narrowed to paths if asked, whose first part lists the changed files with line counts and parts
- A text page; a text that fits is answered unchanged
- The per-file sections of a patch; a part that does not exist is refused as `invalid`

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

- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-tasks.ts`](../actions/actions-tasks.ts.md)
- [`packages/agent-factory/src/actions/map-tools.ts`](../actions/map-tools.ts.md)
- [`packages/agent-factory/src/task/reviewer.ts`](reviewer.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`diffPage`](#interface-diffPage) | function | ×2 | ×2 | Part `part` (default 1) of the diff, or of its `paths`. Part 1 starts with the changed files; every part but the last… | `packages/agent-factory/src/task/diff-pages.ts:149-165` |
| [`textPage`](#interface-textPage) | function | ×2 | ×5 | Part `part` (default 1) of `text`, cut at its lines; a text that fits is answered as it is. `invalid` for a part it… | `packages/agent-factory/src/task/diff-pages.ts:168-174` |
| [`ANSWER_MAX_BYTES`](#interface-ANSWER_MAX_BYTES) | constant | ×1 | ×1 | What one tool answer may hold, with room for the lines around it. | `packages/agent-factory/src/task/diff-pages.ts:12` |
| [`sections`](#interface-sections) | function | ×1 | ×1 | The file sections of a `git diff` patch with the path each names (`diff --git a/&lt;path> b/&lt;path>`), in order. | `packages/agent-factory/src/task/diff-pages.ts:23-30` |

<a id="interface-diffPage"></a>

**`diffPage`** · `packages/agent-factory/src/task/diff-pages.ts:149-165` · function · ×2 files · ×2 uses

```ts
export function diffPage(diff: { paths: readonly string[]; patch: string }, { paths, part = 1 }: { paths?: readonly string[]; part?: number }): string
```

Part `part` (default 1) of the diff, or of its `paths`. Part 1 starts with the changed files; every part but the last
ends with the call for the next. `invalid` for a part the diff does not have.

<a id="interface-textPage"></a>

**`textPage`** · `packages/agent-factory/src/task/diff-pages.ts:168-174` · function · ×2 files · ×5 uses

```ts
export function textPage(text: string, part = 1, param = "part"): string
```

Part `part` (default 1) of `text`, cut at its lines; a text that fits is answered as it is. `invalid` for a part it does not have. `param`: the call's parameter for it.

<a id="interface-ANSWER_MAX_BYTES"></a>

**`ANSWER_MAX_BYTES`** · `packages/agent-factory/src/task/diff-pages.ts:12` · constant · ×1 files · ×1 uses

```ts
export const ANSWER_MAX_BYTES
```

What one tool answer may hold, with room for the lines around it.

<a id="interface-sections"></a>

**`sections`** · `packages/agent-factory/src/task/diff-pages.ts:23-30` · function · ×1 files · ×1 uses

```ts
export function sections(patch: string): { path: string; text: string }[]
```

The file sections of a `git diff` patch with the path each names (`diff --git a/<path> b/<path>`), in order.
