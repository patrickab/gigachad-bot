# `packages/agent-factory/src/base/landed-commits.ts`

The record of landed commits (contract landed-commits): leads from a commit on a target to who made it, one JSON line…

## Directory

- [`packages/agent-factory/src/base/`](../base.md)

## Imports

- [`packages/agent-factory/src/base/home.ts`](home.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](lock.ts.md)
- [`packages/agent-factory/src/base/util.ts`](util.ts.md)

## Imported by

- [`packages/agent-factory/src/plan/plan-landing.ts`](../plan/plan-landing.ts.md)
- [`packages/agent-factory/src/task/ops.ts`](../task/ops.ts.md)
- [`packages/agent-factory/src/wave/wave-review.ts`](../wave/wave-review.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](../wave/wave-views.ts.md)
- [`packages/agent-factory/src/workspace/workspace-land.ts`](../workspace/workspace-land.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`recordLandedCommits`](#interface-recordLandedCommits) | function | ×4 | ×4 | Appends those not recorded yet (same `repo` and `commit`), so a landing that is finished later records once. `at` is… | `packages/agent-factory/src/base/landed-commits.ts:38-55` |
| [`LandedCommit`](#interface-LandedCommit) | interface | ×2 | ×4 |  | `packages/agent-factory/src/base/landed-commits.ts:11-33` |
| [`readLandedCommit`](#interface-readLandedCommit) | function | ×0 | ×0 | The record of `commit`, a full hash or a unique prefix of one; null without one. | `packages/agent-factory/src/base/landed-commits.ts:58-62` |

<a id="interface-recordLandedCommits"></a>

**`recordLandedCommits`** · `packages/agent-factory/src/base/landed-commits.ts:38-55` · function · ×4 files · ×4 uses

```ts
export async function recordLandedCommits(commits: readonly Omit<LandedCommit, "at">[]): Promise<void>
```

Appends those not recorded yet (same `repo` and `commit`), so a landing that is finished later records once. `at` is stamped here.

<a id="interface-LandedCommit"></a>

**`LandedCommit`** · `packages/agent-factory/src/base/landed-commits.ts:11-33` · interface · ×2 files · ×4 uses

```ts
export interface LandedCommit
```

<a id="interface-readLandedCommit"></a>

**`readLandedCommit`** · `packages/agent-factory/src/base/landed-commits.ts:58-62` · function · ×0 files · ×0 uses

```ts
export async function readLandedCommit(repo: string, commit: string): Promise<LandedCommit | null>
```

The record of `commit`, a full hash or a unique prefix of one; null without one.
