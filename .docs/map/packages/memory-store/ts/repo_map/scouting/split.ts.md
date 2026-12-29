# `packages/memory-store/ts/repo_map/scouting/split.ts`

Splits measured files into scout groups near a token target, keeping files of a directory together.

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
