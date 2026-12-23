# `packages/memory-store/ts/repo_map/populate/fan-out.ts`

The notes pass's scouts: packs each group, runs one scout per group through the scout engine, checks the group's files…

## Directory

- [`packages/memory-store/ts/repo_map/populate/`](../populate.md)

## Imports

- [`packages/memory-store/ts/repo_map/index.ts`](../index.ts.md)
- [`packages/memory-store/ts/repo_map/populate/measure.ts`](measure.ts.md)
- [`packages/memory-store/ts/repo_map/populate/pack.ts`](pack.ts.md)
- [`packages/memory-store/ts/repo_map/populate/scout-rounds.ts`](scout-rounds.ts.md)
- [`packages/memory-store/ts/repo_map/populate/types.ts`](types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/populate/populate.ts`](populate.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`populateGroups`](#interface-populateGroups) | function | ×1 | ×1 | Packs every group, runs one scout per group, checks, retries once per group with missed files, checks again. Outcomes… | `packages/memory-store/ts/repo_map/populate/fan-out.ts:31-46` |
| [`FanOutOptions`](#interface-FanOutOptions) | interface | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/populate/fan-out.ts:21-28` |
| [`MAX_CONCURRENT_SCOUTS`](scout-rounds.ts.md#interface-MAX_CONCURRENT_SCOUTS) | re-export | ×0 | ×0 | from packages/memory-store/ts/repo_map/populate/scout-rounds.ts | `packages/memory-store/ts/repo_map/populate/fan-out.ts:19` |
| [`scoutConcern`](#interface-scoutConcern) | function | ×0 | ×0 | The whole text a scout gets; isRewrite: some of the files have notes the scout must replace. | `packages/memory-store/ts/repo_map/populate/fan-out.ts:49-67` |

<a id="interface-populateGroups"></a>

**`populateGroups`** · `packages/memory-store/ts/repo_map/populate/fan-out.ts:31-46` · function · ×1 files · ×1 uses

```ts
export async function populateGroups(options: FanOutOptions): Promise<GroupOutcome[]>
```

Packs every group, runs one scout per group, checks, retries once per group with missed files, checks again. Outcomes in group order.

<a id="interface-FanOutOptions"></a>

**`FanOutOptions`** · `packages/memory-store/ts/repo_map/populate/fan-out.ts:21-28` · interface · ×0 files · ×0 uses

```ts
export interface FanOutOptions
```

<a id="interface-MAX_CONCURRENT_SCOUTS"></a>

**`MAX_CONCURRENT_SCOUTS`** · `packages/memory-store/ts/repo_map/populate/fan-out.ts:19` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/repo_map/populate/scout-rounds.ts`](scout-rounds.ts.md#interface-MAX_CONCURRENT_SCOUTS)

<a id="interface-scoutConcern"></a>

**`scoutConcern`** · `packages/memory-store/ts/repo_map/populate/fan-out.ts:49-67` · function · ×0 files · ×0 uses

```ts
export function scoutConcern(paths: readonly string[], pack: GroupPack, isRewrite: boolean): string
```

The whole text a scout gets; isRewrite: some of the files have notes the scout must replace.
