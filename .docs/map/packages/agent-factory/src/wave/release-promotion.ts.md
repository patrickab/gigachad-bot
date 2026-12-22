# `packages/agent-factory/src/wave/release-promotion.ts`

The factory's release against its repository's master (`release.status`) and a promotion started by an action…

## Directory

- [`packages/agent-factory/src/wave/`](../wave.md)

## Imports

- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/job.ts`](../base/job.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](../base/settings.ts.md)
- [`packages/agent-factory/src/base/spawn.ts`](../base/spawn.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](../task/tasks.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](wave-store.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-release.ts`](../actions/actions-release.ts.md)
- [`packages/agent-factory/src/views/cards.ts`](../views/cards.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Promotion`](#interface-Promotion) | interface | ×1 | ×2 |  | `packages/agent-factory/src/wave/release-promotion.ts:31-44` |
| [`ReleaseStatus`](#interface-ReleaseStatus) | interface | ×1 | ×2 |  | `packages/agent-factory/src/wave/release-promotion.ts:46-62` |
| [`releaseStatus`](#interface-releaseStatus) | function | ×1 | ×1 | The current release against master's head of the factory's repository `repo`. | `packages/agent-factory/src/wave/release-promotion.ts:119-144` |
| [`startPromotion`](#interface-startPromotion) | function | ×1 | ×1 | `release.promote`: starts the promotion of master's head of `repo`; answers it running. | `packages/agent-factory/src/wave/release-promotion.ts:156-169` |

<a id="interface-Promotion"></a>

**`Promotion`** · `packages/agent-factory/src/wave/release-promotion.ts:31-44` · interface · ×1 files · ×2 uses

```ts
export interface Promotion
```

<a id="interface-ReleaseStatus"></a>

**`ReleaseStatus`** · `packages/agent-factory/src/wave/release-promotion.ts:46-62` · interface · ×1 files · ×2 uses

```ts
export interface ReleaseStatus
```

<a id="interface-releaseStatus"></a>

**`releaseStatus`** · `packages/agent-factory/src/wave/release-promotion.ts:119-144` · function · ×1 files · ×1 uses

```ts
export async function releaseStatus(repo: string): Promise<ReleaseStatus>
```

The current release against master's head of the factory's repository `repo`.

<a id="interface-startPromotion"></a>

**`startPromotion`** · `packages/agent-factory/src/wave/release-promotion.ts:156-169` · function · ×1 files · ×1 uses

```ts
export async function startPromotion(repo: string, env: RunnerEnv): Promise<Promotion>
```

`release.promote`: starts the promotion of master's head of `repo`; answers it running.
