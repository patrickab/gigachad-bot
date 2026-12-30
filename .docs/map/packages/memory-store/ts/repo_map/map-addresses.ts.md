# `packages/memory-store/ts/repo_map/map-addresses.ts`

Turns what an agent names (a full path, a folder ID or `<folder ID>/<file name>`) into full paths of one tree.

## Directory

- [`packages/memory-store/ts/repo_map/`](../repo_map.md)

## Imports

- [`packages/memory-store/ts/repo_map/folder-ids.ts`](folder-ids.ts.md)
- [`packages/memory-store/ts/repo_map/folder-moves.ts`](folder-moves.ts.md)
- [`packages/memory-store/ts/repo_map/git.ts`](git.ts.md)
- [`packages/memory-store/ts/repo_map/paths.ts`](paths.ts.md)
- [`packages/memory-store/ts/repo_map/types.ts`](types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MapAddress`](#interface-MapAddress) | type | ×1 | ×0 |  | `packages/memory-store/ts/repo_map/map-addresses.ts:11-15` |
| [`resolveMapAddresses`](#interface-resolveMapAddresses) | function | ×1 | ×0 | The full path of each address in the tree of `options.commit`, else of the working tree, in the order given. | `packages/memory-store/ts/repo_map/map-addresses.ts:25-40` |

<a id="interface-MapAddress"></a>

**`MapAddress`** · `packages/memory-store/ts/repo_map/map-addresses.ts:11-15` · type · ×1 files · ×0 uses

```ts
export type MapAddress
```

<a id="interface-resolveMapAddresses"></a>

**`resolveMapAddresses`** · `packages/memory-store/ts/repo_map/map-addresses.ts:25-40` · function · ×1 files · ×0 uses

```ts
export async function resolveMapAddresses(
  repositoryDir: string,
  addresses: readonly string[],
  options: { commit?: string } = {},
): Promise<MapAddress[]>
```

The full path of each address in the tree of `options.commit`, else of the working tree, in the order given.
