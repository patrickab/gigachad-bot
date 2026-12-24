# `packages/memory-store/ts/repo_map/populate/split.ts`

Divides the files of a populate run into groups of related files, each about the size one scout can handle.

A scout (a read-only agent) gets one group to write notes for. Groups follow the directory tree, so files of one directory stay together unless the directory is too large. Small leftovers are merged into a neighbouring group.

Consumes:
- Files with their measured token counts, and a target size per group

Provides:
- Numbered groups in tree order, labelled with the directories they cover

Invariants:
- Pure, and the order of the input does not matter
- Every file is in exactly one group; a duplicate path is an error

Facts:
- The upper limit of one and a half times the target is not strict, although the header comment says only a single larger file exceeds it: a small open group still takes a large next part when that brings it closer to the aimed size
- Groups below half the target are merged only while the result stays within the upper limit, so a small group can remain
- A directory's own files come before its subdirectories; when split they stay in name order, so files sharing a name prefix stay together

## Directory

- [`packages/memory-store/ts/repo_map/populate/`](../populate.md)

## Imports

- [`packages/memory-store/ts/repo_map/populate/types.ts`](types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/checks/check-pass.ts`](../checks/check-pass.ts.md)
- [`packages/memory-store/ts/repo_map/cli/populate.ts`](../cli/populate.ts.md)
- [`packages/memory-store/ts/repo_map/explore/decoupling-pass.ts`](../explore/decoupling-pass.ts.md)
- [`packages/memory-store/ts/repo_map/populate/populate.ts`](populate.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`splitIntoGroups`](#interface-splitIntoGroups) | function | ×3 | ×3 | Split `files` into groups of about `targetTokens` tokens each. | `packages/memory-store/ts/repo_map/populate/split.ts:37-50` |
| [`DEFAULT_TARGET_TOKENS`](#interface-DEFAULT_TARGET_TOKENS) | constant | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/populate/split.ts:13` |

<a id="interface-splitIntoGroups"></a>

**`splitIntoGroups`** · `packages/memory-store/ts/repo_map/populate/split.ts:37-50` · function · ×3 files · ×3 uses

```ts
export function splitIntoGroups(files: readonly SizedFile[], targetTokens: number): Group[]
```

Split `files` into groups of about `targetTokens` tokens each.

<a id="interface-DEFAULT_TARGET_TOKENS"></a>

**`DEFAULT_TARGET_TOKENS`** · `packages/memory-store/ts/repo_map/populate/split.ts:13` · constant · ×1 files · ×1 uses

```ts
export const DEFAULT_TARGET_TOKENS
```
