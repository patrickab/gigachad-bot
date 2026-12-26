# `packages/agent-factory/src/central-worktree/land.ts`

Lands a central branch on its target (contract central-branch), and does what follows a landing: tells what lands on…

## Directory

- [`packages/agent-factory/src/central-worktree/`](../central-worktree.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/config.ts`](../base/config.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/spawn.ts`](../base/spawn.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/central-worktree/central.ts`](central.ts.md)
- [`packages/agent-factory/src/central-worktree/sync.ts`](sync.ts.md)
- [`packages/agent-factory/src/task/commitmsg.ts`](../task/commitmsg.ts.md)
- [`packages/agent-factory/src/task/gates.ts`](../task/gates.ts.md)
- [`packages/agent-factory/src/task/land-hook.ts`](../task/land-hook.ts.md)
- [`packages/agent-factory/src/task/landing-commit.ts`](../task/landing-commit.ts.md)
- [`packages/agent-factory/src/task/merge.ts`](../task/merge.ts.md)
- [`packages/agent-factory/src/task/state.ts`](../task/state.ts.md)
- [`packages/agent-factory/src/task/upstream.ts`](../task/upstream.ts.md)

## Imported by

- [`packages/agent-factory/src/central-worktree/central-test-kit.ts`](central-test-kit.ts.md)
- [`packages/agent-factory/src/central-worktree/central.ts`](central.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`followLanding`](#interface-followLanding) | function | ×4 | ×3 | What follows the landing of `central` at `commit`, once the kind recorded it. Answers what the push did; null when… | `packages/agent-factory/src/central-worktree/land.ts:161-171` |
| [`landCentral`](#interface-landCentral) | function | ×4 | ×3 | Lands `central` on its target. | `packages/agent-factory/src/central-worktree/land.ts:73-100` |
| [`isPublished`](#interface-isPublished) | function | ×3 | ×2 | Whether a landing of the central branch is followed by the push and `hooks.after_land` (`rules.publishesOn`). | `packages/agent-factory/src/central-worktree/land.ts:174-176` |
| [`publishLanding`](#interface-publishLanding) | function | ×2 | ×1 | Pushes `commit`, landed on `target`, tells the target's dependents when the push brought another host's landing in, and… | `packages/agent-factory/src/central-worktree/land.ts:146-155` |
| [`CentralLanding`](#interface-CentralLanding) | interface | ×1 | ×1 | What a kind supplies for one landing. | `packages/agent-factory/src/central-worktree/land.ts:32-64` |
| [`LandingFollowUp`](#interface-LandingFollowUp) | interface | ×0 | ×0 | Whom the landing belongs to, for `hooks.after_land` and the notice of its end. | `packages/agent-factory/src/central-worktree/land.ts:124-133` |
| [`LandingOutcome`](#interface-LandingOutcome) | interface | ×0 | ×0 | How a landing ended: as a merge does (`MergeResult`), `merged` with the commit the target moved to. | `packages/agent-factory/src/central-worktree/land.ts:67-70` |
| [`Publication`](#interface-Publication) | interface | ×0 | ×0 |  | `packages/agent-factory/src/central-worktree/land.ts:135-140` |

<a id="interface-followLanding"></a>

**`followLanding`** · `packages/agent-factory/src/central-worktree/land.ts:161-171` · function · ×4 files · ×3 uses

```ts
export async function followLanding(central: CentralBranch, commit: string, followUp: LandingFollowUp): Promise<PushOutcome | null>
```

What follows the landing of `central` at `commit`, once the kind recorded it. Answers what the push did; null when
nothing was to be pushed. Throws when the hook does not start; the landing stands.

<a id="interface-landCentral"></a>

**`landCentral`** · `packages/agent-factory/src/central-worktree/land.ts:73-100` · function · ×4 files · ×3 uses

```ts
export async function landCentral(central: CentralBranch, landing: CentralLanding): Promise<LandingOutcome>
```

Lands `central` on its target.

<a id="interface-isPublished"></a>

**`isPublished`** · `packages/agent-factory/src/central-worktree/land.ts:174-176` · function · ×3 files · ×2 uses

```ts
export async function isPublished(central: CentralBranch): Promise<boolean>
```

Whether a landing of the central branch is followed by the push and `hooks.after_land` (`rules.publishesOn`).

<a id="interface-publishLanding"></a>

**`publishLanding`** · `packages/agent-factory/src/central-worktree/land.ts:146-155` · function · ×2 files · ×1 uses

```ts
export async function publishLanding(repo: string, target: string, commit: string, { config, env, plan = null, origin = null, skipsGates = false }: LandingFollowUp): Promise<Publication>
```

Pushes `commit`, landed on `target`, tells the target's dependents when the push brought another host's landing in,
and starts `hooks.after_land`. A hook that does not start is answered, not thrown: the push happened.

<a id="interface-CentralLanding"></a>

**`CentralLanding`** · `packages/agent-factory/src/central-worktree/land.ts:32-64` · interface · ×1 files · ×1 uses

```ts
export interface CentralLanding
```

What a kind supplies for one landing.

<a id="interface-LandingFollowUp"></a>

**`LandingFollowUp`** · `packages/agent-factory/src/central-worktree/land.ts:124-133` · interface · ×0 files · ×0 uses

```ts
export interface LandingFollowUp
```

Whom the landing belongs to, for `hooks.after_land` and the notice of its end.

<a id="interface-LandingOutcome"></a>

**`LandingOutcome`** · `packages/agent-factory/src/central-worktree/land.ts:67-70` · interface · ×0 files · ×0 uses

```ts
export interface LandingOutcome
```

How a landing ended: as a merge does (`MergeResult`), `merged` with the commit the target moved to.

<a id="interface-Publication"></a>

**`Publication`** · `packages/agent-factory/src/central-worktree/land.ts:135-140` · interface · ×0 files · ×0 uses

```ts
export interface Publication
```
