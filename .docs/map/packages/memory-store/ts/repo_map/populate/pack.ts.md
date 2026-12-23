# `packages/memory-store/ts/repo_map/populate/pack.ts`

Packs a group's files for a scout: a header of each file's repo-map content hash, then Repomix's xml pack, delivered as…

## Directory

- [`packages/memory-store/ts/repo_map/populate/`](../populate.md)

## Imports

- [`packages/memory-store/ts/repo_map/index.ts`](../index.ts.md)
- [`packages/memory-store/ts/repo_map/populate/types.ts`](types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/populate/fan-out.ts`](fan-out.ts.md)
- [`packages/memory-store/ts/repo_map/populate/overview-pass.ts`](overview-pass.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`splitIntoParts`](#interface-splitIntoParts) | function | ×1 | ×1 | Pure: consecutive parts of `text`, cut at line ends; each within both limits. A single line above PART_MAX_BYTES is a… | `packages/memory-store/ts/repo_map/populate/pack.ts:27-45` |
| [`writeGroupPack`](#interface-writeGroupPack) | function | ×1 | ×1 | Packs exactly `paths` into `packDirectory` (created). | `packages/memory-store/ts/repo_map/populate/pack.ts:48-60` |
| [`PART_MAX_BYTES`](#interface-PART_MAX_BYTES) | constant | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/populate/pack.ts:18` |
| [`PART_MAX_LINES`](#interface-PART_MAX_LINES) | constant | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/populate/pack.ts:19` |

<a id="interface-splitIntoParts"></a>

**`splitIntoParts`** · `packages/memory-store/ts/repo_map/populate/pack.ts:27-45` · function · ×1 files · ×1 uses

```ts
export function splitIntoParts(text: string): string[]
```

Pure: consecutive parts of `text`, cut at line ends; each within both limits. A single line above PART_MAX_BYTES is a part of its own, uncut. Joined, the parts are `text`.

<a id="interface-writeGroupPack"></a>

**`writeGroupPack`** · `packages/memory-store/ts/repo_map/populate/pack.ts:48-60` · function · ×1 files · ×1 uses

```ts
export async function writeGroupPack(repositoryDir: string, paths: readonly string[], packDirectory: string): Promise<GroupPack>
```

Packs exactly `paths` into `packDirectory` (created).

<a id="interface-PART_MAX_BYTES"></a>

**`PART_MAX_BYTES`** · `packages/memory-store/ts/repo_map/populate/pack.ts:18` · constant · ×0 files · ×0 uses

```ts
export const PART_MAX_BYTES
```

<a id="interface-PART_MAX_LINES"></a>

**`PART_MAX_LINES`** · `packages/memory-store/ts/repo_map/populate/pack.ts:19` · constant · ×0 files · ×0 uses

```ts
export const PART_MAX_LINES
```
