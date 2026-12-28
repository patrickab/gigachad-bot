# `packages/memory-store/ts/repo_map/scouting/split.ts`

Splits measured files into scout groups near a token target, keeping files of a directory together.

## Directory

- [`packages/memory-store/ts/repo_map/scouting/`](../scouting.md)

## Imports

- [`packages/memory-store/ts/repo_map/scouting/types.ts`](types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/checks/check-pass.ts`](../checks/check-pass.ts.md)
- [`packages/memory-store/ts/repo_map/explore/decoupling-pass.ts`](../explore/decoupling-pass.ts.md)
- [`packages/memory-store/ts/repo_map/populate/populate.ts`](../populate/populate.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`splitIntoGroups`](#interface-splitIntoGroups) | function | ×3 | ×3 | Every file lands in one group; groups and files follow the tree (own files before subdirectories, names by code unit),… | `packages/memory-store/ts/repo_map/scouting/split.ts:29-42` |

<a id="interface-splitIntoGroups"></a>

**`splitIntoGroups`** · `packages/memory-store/ts/repo_map/scouting/split.ts:29-42` · function · ×3 files · ×3 uses

```ts
export function splitIntoGroups(files: readonly SizedFile[], targetTokens: number): Group[]
```

Every file lands in one group; groups and files follow the tree (own files before subdirectories, names by code
unit), whatever the input order. Only a single file above 1.5 times `targetTokens` makes a group that large.
