# `packages/agent-factory/src/wave/release-promotion.ts`

Shows how far the running factory release lags behind master and promotes master to the new release in the background.
Entry: Background process that runs one promotion of the factory release

Once a release was promoted, the factory runs from it, not from the repository's working code. This file backs the status and promote actions a user interface offers for that: it says what a promotion would bring and whether one may start now, and runs it as a detached job because the scenario tests in it take minutes.

Consumes:
- The repository's master, which must hold the factory's src/release.ts, else the call is refused
- The current link in the releases directory, for the running release and when it was last switched
- The promote command of release.ts, which does the actual work
- The live runners of all tasks and open waves on the machine

Provides:
- The release status: waiting commits, running work, whether a promotion may start and how the last one ended
- A started promotion whose progress and log can be read later

Invariants:
- The promote action starts no promotion while any task or wave runner lives, whatever its repository; the promote command of release.ts, called directly, does not look at them
- Only one promotion started by the action runs at a time: all share one job id, whose lock refuses a second; one started with release.ts directly is not refused but waits for release.ts's own lock
- A promotion succeeded only when the current link points at the promoted commit

State:
- promotions/ in the factory home: last.json, last.log and the runner lock; the next promotion replaces the record and the log

Facts:
- The promote command's exit code is not enough: a promotion that does not move forward exits 0 and leaves the current release
- The release counts as behind only when waiting commits touch the factory's package or a workspace package it depends on, since master also moves with unrelated commits of the monorepo
- The switch time is the modification time of the link itself, so a rollback changes it too
- A promotion whose runner died without recording an end is shown as failed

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
| [`Promotion`](#interface-Promotion) | interface | ×1 | ×2 |  | `packages/agent-factory/src/wave/release-promotion.ts:32-45` |
| [`ReleaseStatus`](#interface-ReleaseStatus) | interface | ×1 | ×2 |  | `packages/agent-factory/src/wave/release-promotion.ts:47-63` |
| [`releaseStatus`](#interface-releaseStatus) | function | ×1 | ×1 | The current release against master's head of the factory's repository `repo`. | `packages/agent-factory/src/wave/release-promotion.ts:120-146` |
| [`startPromotion`](#interface-startPromotion) | function | ×1 | ×1 | `release.promote`: starts the promotion of master's head of `repo`; answers it running. | `packages/agent-factory/src/wave/release-promotion.ts:158-171` |

<a id="interface-Promotion"></a>

**`Promotion`** · `packages/agent-factory/src/wave/release-promotion.ts:32-45` · interface · ×1 files · ×2 uses

```ts
export interface Promotion
```

<a id="interface-ReleaseStatus"></a>

**`ReleaseStatus`** · `packages/agent-factory/src/wave/release-promotion.ts:47-63` · interface · ×1 files · ×2 uses

```ts
export interface ReleaseStatus
```

<a id="interface-releaseStatus"></a>

**`releaseStatus`** · `packages/agent-factory/src/wave/release-promotion.ts:120-146` · function · ×1 files · ×1 uses

```ts
export async function releaseStatus(repo: string): Promise<ReleaseStatus>
```

The current release against master's head of the factory's repository `repo`.

<a id="interface-startPromotion"></a>

**`startPromotion`** · `packages/agent-factory/src/wave/release-promotion.ts:158-171` · function · ×1 files · ×1 uses

```ts
export async function startPromotion(repo: string, env: RunnerEnv): Promise<Promotion>
```

`release.promote`: starts the promotion of master's head of `repo`; answers it running.
