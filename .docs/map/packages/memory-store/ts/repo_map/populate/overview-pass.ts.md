# `packages/memory-store/ts/repo_map/populate/overview-pass.ts`

The overviews pass: writes directory overviews through scouts, depth by depth from the deepest directory up to the root.

## Directory

- [`packages/memory-store/ts/repo_map/populate/`](../populate.md)

## Imports

- [`packages/memory-store/ts/repo_map/index.ts`](../index.ts.md)
- [`packages/memory-store/ts/repo_map/populate/measure.ts`](measure.ts.md)
- [`packages/memory-store/ts/repo_map/populate/overview-views.ts`](overview-views.ts.md)
- [`packages/memory-store/ts/repo_map/populate/pack.ts`](pack.ts.md)
- [`packages/memory-store/ts/repo_map/populate/scout-rounds.ts`](scout-rounds.ts.md)
- [`packages/memory-store/ts/repo_map/populate/types.ts`](types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/populate/populate.ts`](populate.ts.md)
- [`packages/memory-store/ts/repo_map/populate/report.ts`](report.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`OverviewGroupOutcome`](#interface-OverviewGroupOutcome) | interface | ×2 | ×3 | written: the group's directories with a structured, current overview after the pass (under isRewrite: also a new… | `packages/memory-store/ts/repo_map/populate/overview-pass.ts:46-51` |
| [`predictOverviewGroups`](#interface-predictOverviewGroups) | function | ×1 | ×1 | The groups a run would start, estimated from the map as it is now (for --dry-run); deepest depth first. | `packages/memory-store/ts/repo_map/populate/overview-pass.ts:77-93` |
| [`writeOverviews`](#interface-writeOverviews) | function | ×1 | ×1 | Runs the pass, deepest depth first; outcomes in run order. | `packages/memory-store/ts/repo_map/populate/overview-pass.ts:54-74` |
| [`OverviewPassOptions`](#interface-OverviewPassOptions) | interface | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/populate/overview-pass.ts:35-43` |

<a id="interface-OverviewGroupOutcome"></a>

**`OverviewGroupOutcome`** · `packages/memory-store/ts/repo_map/populate/overview-pass.ts:46-51` · interface · ×2 files · ×3 uses

```ts
export interface OverviewGroupOutcome
```

written: the group's directories with a structured, current overview after the pass (under isRewrite: also a new version); missed: the others.

<a id="interface-predictOverviewGroups"></a>

**`predictOverviewGroups`** · `packages/memory-store/ts/repo_map/populate/overview-pass.ts:77-93` · function · ×1 files · ×1 uses

```ts
export async function predictOverviewGroups(
  repositoryDir: string,
  targetTokens: number,
  isRewrite: boolean,
  scope: readonly string[],
): Promise<OverviewGroup[]>
```

The groups a run would start, estimated from the map as it is now (for --dry-run); deepest depth first.

<a id="interface-writeOverviews"></a>

**`writeOverviews`** · `packages/memory-store/ts/repo_map/populate/overview-pass.ts:54-74` · function · ×1 files · ×1 uses

```ts
export async function writeOverviews(options: OverviewPassOptions): Promise<OverviewGroupOutcome[]>
```

Runs the pass, deepest depth first; outcomes in run order.

<a id="interface-OverviewPassOptions"></a>

**`OverviewPassOptions`** · `packages/memory-store/ts/repo_map/populate/overview-pass.ts:35-43` · interface · ×0 files · ×0 uses

```ts
export interface OverviewPassOptions
```
