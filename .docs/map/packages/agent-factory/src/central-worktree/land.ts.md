# `packages/agent-factory/src/central-worktree/land.ts`

Lands a central branch on its target, then pushes it, starts the after-land hook and updates dependent branches.

A central branch is the git branch where a plan, a wave or a workspace collects work. A kind lands in two steps: the merge, and after the kind has recorded it, what follows. The push and hook step also serves a lone task's landing.

Consumes:
- The kind's rules: how it lands, which gates it passes, and on which targets the map is rendered and the landing published
- The merge of `task/merge.ts`, and the push and `hooks.after_land` of `task/land-hook.ts`
- From the kind: the commit message, or for a clean history the messages and goals of its commits, changelog entries and whom the gate runs are recorded for

Provides:
- A landing that answers a conflict, a failing gate or a refused move as a value, with the target unmoved
- The push and after-land hook for landings, a lone task's too
- Whether a central branch's landing is published on its target

Invariants:
- The kind records its landing between the merge and the follow-up: dependents may only hear of a commit recorded as landed
- A kind that lands with `merge-gates` never skips them: asking for it throws
- The push after a landing gets the same gate choice as the merge, for a merge with what another host landed

Facts:
- A landing that lacks the input its kind's way of landing needs (message or clean-history commits) throws
- A published landing first brings in what other hosts landed on the target, so its gates see that too
- The follow-up tells dependents for `merge-gates` kinds; for others only when the push brought another host's landing in
- A hook that does not start is returned by the publish step and thrown by the follow-up; the landing stands either way
- A wave has no central worktree, so its landing has to name the folder it runs in
- Gates of the other kinds count no earlier run, while `merge-gates` do not run again on an already proven commit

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
| [`followLanding`](#interface-followLanding) | function | ×4 | ×3 | What follows the landing of `central` at `commit`, once the kind recorded it. Answers what the push did; null when… | `packages/agent-factory/src/central-worktree/land.ts:169-179` |
| [`landCentral`](#interface-landCentral) | function | ×4 | ×3 | Lands `central` on its target. | `packages/agent-factory/src/central-worktree/land.ts:74-102` |
| [`isPublished`](#interface-isPublished) | function | ×3 | ×2 | Whether a landing of the central branch is followed by the push and `hooks.after_land` (`rules.publishesOn`). | `packages/agent-factory/src/central-worktree/land.ts:182-184` |
| [`publishLanding`](#interface-publishLanding) | function | ×2 | ×1 | Pushes `commit`, landed on `target`, tells the target's dependents when the push brought another host's landing in, and… | `packages/agent-factory/src/central-worktree/land.ts:154-163` |
| [`CentralLanding`](#interface-CentralLanding) | interface | ×1 | ×1 | What a kind supplies for one landing. | `packages/agent-factory/src/central-worktree/land.ts:31-65` |
| [`LandingFollowUp`](#interface-LandingFollowUp) | interface | ×0 | ×0 | Whom the landing belongs to, for `hooks.after_land` and the notice of its end. | `packages/agent-factory/src/central-worktree/land.ts:129-138` |
| [`LandingOutcome`](#interface-LandingOutcome) | interface | ×0 | ×0 | How a landing ended: as a merge does (`MergeResult`), `merged` with the commit the target moved to. | `packages/agent-factory/src/central-worktree/land.ts:68-71` |
| [`Publication`](#interface-Publication) | interface | ×0 | ×0 |  | `packages/agent-factory/src/central-worktree/land.ts:143-148` |
| [`PublicationInput`](#interface-PublicationInput) | type | ×0 | ×0 | `LandingFollowUp` with the gates the landing had to pass: a merge with another host's landing passes them before it is… | `packages/agent-factory/src/central-worktree/land.ts:141` |

<a id="interface-followLanding"></a>

**`followLanding`** · `packages/agent-factory/src/central-worktree/land.ts:169-179` · function · ×4 files · ×3 uses

```ts
export async function followLanding(central: CentralBranch, commit: string, followUp: LandingFollowUp): Promise<PushOutcome | null>
```

What follows the landing of `central` at `commit`, once the kind recorded it. Answers what the push did; null when
nothing was to be pushed. Throws when the hook does not start; the landing stands.

<a id="interface-landCentral"></a>

**`landCentral`** · `packages/agent-factory/src/central-worktree/land.ts:74-102` · function · ×4 files · ×3 uses

```ts
export async function landCentral(central: CentralBranch, landing: CentralLanding): Promise<LandingOutcome>
```

Lands `central` on its target.

<a id="interface-isPublished"></a>

**`isPublished`** · `packages/agent-factory/src/central-worktree/land.ts:182-184` · function · ×3 files · ×2 uses

```ts
export async function isPublished(central: CentralBranch): Promise<boolean>
```

Whether a landing of the central branch is followed by the push and `hooks.after_land` (`rules.publishesOn`).

<a id="interface-publishLanding"></a>

**`publishLanding`** · `packages/agent-factory/src/central-worktree/land.ts:154-163` · function · ×2 files · ×1 uses

```ts
export async function publishLanding(repo: string, target: string, commit: string, { config, env, gates, plan = null, origin = null }: PublicationInput): Promise<Publication>
```

Pushes `commit`, landed on `target`, tells the target's dependents when the push brought another host's landing in,
and starts `hooks.after_land`. A hook that does not start is answered, not thrown: the push happened.

<a id="interface-CentralLanding"></a>

**`CentralLanding`** · `packages/agent-factory/src/central-worktree/land.ts:31-65` · interface · ×1 files · ×1 uses

```ts
export interface CentralLanding
```

What a kind supplies for one landing.

<a id="interface-LandingFollowUp"></a>

**`LandingFollowUp`** · `packages/agent-factory/src/central-worktree/land.ts:129-138` · interface · ×0 files · ×0 uses

```ts
export interface LandingFollowUp
```

Whom the landing belongs to, for `hooks.after_land` and the notice of its end.

<a id="interface-LandingOutcome"></a>

**`LandingOutcome`** · `packages/agent-factory/src/central-worktree/land.ts:68-71` · interface · ×0 files · ×0 uses

```ts
export interface LandingOutcome
```

How a landing ended: as a merge does (`MergeResult`), `merged` with the commit the target moved to.

<a id="interface-Publication"></a>

**`Publication`** · `packages/agent-factory/src/central-worktree/land.ts:143-148` · interface · ×0 files · ×0 uses

```ts
export interface Publication
```

<a id="interface-PublicationInput"></a>

**`PublicationInput`** · `packages/agent-factory/src/central-worktree/land.ts:141` · type · ×0 files · ×0 uses

```ts
export type PublicationInput
```

`LandingFollowUp` with the gates the landing had to pass: a merge with another host's landing passes them before it is pushed.
