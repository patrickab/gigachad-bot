# `packages/memory-store/ts/repo_map/scouting/split.ts`

Pure split of measured files into scout groups near a token target.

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
| [`splitIntoGroups`](#interface-splitIntoGroups) | function | ×3 | ×3 | Split `files` into groups of about `targetTokens` tokens each. | `packages/memory-store/ts/repo_map/scouting/split.ts:36-49` |

<a id="interface-splitIntoGroups"></a>

**`splitIntoGroups`** · `packages/memory-store/ts/repo_map/scouting/split.ts:36-49` · function · ×3 files · ×3 uses

```ts
export function splitIntoGroups(files: readonly SizedFile[], targetTokens: number): Group[]
```

Split `files` into groups of about `targetTokens` tokens each.
