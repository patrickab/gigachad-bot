# `packages/agent-factory/src/task/diff-pages.ts`

A diff or another long text as an agent reads it: numbered parts, each below what one tool answer may hold.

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
| [`diffPage`](#interface-diffPage) | function | ×2 | ×2 | Part `part` (default 1) of the diff, or of its `paths`. Part 1 starts with the changed files; every part but the last… | `packages/agent-factory/src/task/diff-pages.ts:146-162` |
| [`textPage`](#interface-textPage) | function | ×2 | ×3 | Part `part` (default 1) of `text`, cut at its lines; a text that fits is answered as it is. `invalid` for a part it… | `packages/agent-factory/src/task/diff-pages.ts:165-171` |
| [`ANSWER_MAX_BYTES`](#interface-ANSWER_MAX_BYTES) | constant | ×1 | ×1 | What one tool answer may hold, with room for the lines around it. | `packages/agent-factory/src/task/diff-pages.ts:12` |
| [`sections`](#interface-sections) | function | ×1 | ×1 | The file sections of a `git diff` patch with the path each names (`diff --git a/&lt;path> b/&lt;path>`), in order. | `packages/agent-factory/src/task/diff-pages.ts:23-30` |

<a id="interface-diffPage"></a>

**`diffPage`** · `packages/agent-factory/src/task/diff-pages.ts:146-162` · function · ×2 files · ×2 uses

```ts
export function diffPage(diff: { paths: readonly string[]; patch: string }, { paths, part = 1 }: { paths?: readonly string[]; part?: number }): string
```

Part `part` (default 1) of the diff, or of its `paths`. Part 1 starts with the changed files; every part but the last
ends with the call for the next. `invalid` for a part the diff does not have.

<a id="interface-textPage"></a>

**`textPage`** · `packages/agent-factory/src/task/diff-pages.ts:165-171` · function · ×2 files · ×3 uses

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
