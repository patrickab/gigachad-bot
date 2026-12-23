# `packages/memory-store/ts/repo_map/populate/split.ts`

Pure split of measured files into scout groups near a token target.

## Directory

- [`packages/memory-store/ts/repo_map/populate/`](../populate.md)

## Imports

- [`packages/memory-store/ts/repo_map/populate/types.ts`](types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/cli/populate.ts`](../cli/populate.ts.md)
- [`packages/memory-store/ts/repo_map/populate/populate.ts`](populate.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DEFAULT_TARGET_TOKENS`](#interface-DEFAULT_TARGET_TOKENS) | constant | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/populate/split.ts:13` |
| [`splitIntoGroups`](#interface-splitIntoGroups) | function | ×1 | ×1 | Split `files` into groups of about `targetTokens` tokens each. | `packages/memory-store/ts/repo_map/populate/split.ts:37-50` |

<a id="interface-DEFAULT_TARGET_TOKENS"></a>

**`DEFAULT_TARGET_TOKENS`** · `packages/memory-store/ts/repo_map/populate/split.ts:13` · constant · ×1 files · ×1 uses

```ts
export const DEFAULT_TARGET_TOKENS
```

<a id="interface-splitIntoGroups"></a>

**`splitIntoGroups`** · `packages/memory-store/ts/repo_map/populate/split.ts:37-50` · function · ×1 files · ×1 uses

```ts
export function splitIntoGroups(files: readonly SizedFile[], targetTokens: number): Group[]
```

Split `files` into groups of about `targetTokens` tokens each.
