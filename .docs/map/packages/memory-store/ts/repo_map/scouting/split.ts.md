# `packages/memory-store/ts/repo_map/scouting/split.ts`

Splits measured files into scout groups near a token target, keeping the files of a directory together.

Consumes:
- Files with their token counts and a positive token target

Provides:
- Groups covering every file once, in tree order whatever the input order, each labelled with its directory parts
- Grouping of consecutive items up to a target, for passes that need no tree

Invariants:
- Grouping is deterministic: names are ordered by code unit

Facts:
- A group can exceed 1.5 times the target without any single file that large, despite the doc comment: the sweep may add a part of up to 1.5 times the target to a small open group (target 100, parts 10, 150, 80 give a group of 160)
- A directory is split only when it holds more than 1.5 times the target; its own files then form their own parts
- A group below half the target stays when merging it with its smaller neighbour would pass 1.5 times the target
- A duplicate input path or a target that is not positive throws

## Directory

- [`packages/memory-store/ts/repo_map/scouting/`](../scouting.md)

## Imports

- [`packages/memory-store/ts/repo_map/paths.ts`](../paths.ts.md)
- [`packages/memory-store/ts/repo_map/scouting/types.ts`](types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/checks/check-pass.ts`](../checks/check-pass.ts.md)
- [`packages/memory-store/ts/repo_map/explore/decoupling-pass.ts`](../explore/decoupling-pass.ts.md)
- [`packages/memory-store/ts/repo_map/populate/overview-pass.ts`](../populate/overview-pass.ts.md)
- [`packages/memory-store/ts/repo_map/populate/populate.ts`](../populate/populate.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`splitIntoGroups`](#interface-splitIntoGroups) | function | ×3 | ×3 | Every file lands in one group; groups and files follow the tree (own files before subdirectories, names by code unit),… | `packages/memory-store/ts/repo_map/scouting/split.ts:30-43` |
| [`groupUpToTarget`](#interface-groupUpToTarget) | function | ×2 | ×2 | Groups consecutive items up to `targetTokens`; a single larger one is a group of its own. | `packages/memory-store/ts/repo_map/scouting/split.ts:46-54` |

<a id="interface-splitIntoGroups"></a>

**`splitIntoGroups`** · `packages/memory-store/ts/repo_map/scouting/split.ts:30-43` · function · ×3 files · ×3 uses

```ts
export function splitIntoGroups(files: readonly SizedFile[], targetTokens: number): Group[]
```

Every file lands in one group; groups and files follow the tree (own files before subdirectories, names by code
unit), whatever the input order. Only a single file above 1.5 times `targetTokens` makes a group that large.

<a id="interface-groupUpToTarget"></a>

**`groupUpToTarget`** · `packages/memory-store/ts/repo_map/scouting/split.ts:46-54` · function · ×2 files · ×2 uses

```ts
export function groupUpToTarget<Item extends { tokens: number }>(items: readonly Item[], targetTokens: number): Item[][]
```

Groups consecutive items up to `targetTokens`; a single larger one is a group of its own.
