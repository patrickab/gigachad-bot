# `packages/agent-factory/src/plan/plan-landing.ts`

A plan's landing (`plans.finish`, `actions-plans.ts`): its central branch, synced with its target and proven green,…

## Directory

- [`packages/agent-factory/src/plan/`](../plan.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/card.ts`](../base/card.ts.md)
- [`packages/agent-factory/src/base/config.ts`](../base/config.ts.md)
- [`packages/agent-factory/src/base/dependency-checkouts.ts`](../base/dependency-checkouts.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](../base/lock.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](../base/settings.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/plan/owner-notes.ts`](owner-notes.ts.md)
- [`packages/agent-factory/src/plan/plan-approval.ts`](plan-approval.ts.md)
- [`packages/agent-factory/src/plan/plan-state.ts`](plan-state.ts.md)
- [`packages/agent-factory/src/plan/plan-store.ts`](plan-store.ts.md)
- [`packages/agent-factory/src/task/land-hook.ts`](../task/land-hook.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/task/merge.ts`](../task/merge.ts.md)
- [`packages/agent-factory/src/task/state.ts`](../task/state.ts.md)
- [`packages/agent-factory/src/task/target-moved.ts`](../task/target-moved.ts.md)
- [`packages/agent-factory/src/wave/gates-prove.ts`](../wave/gates-prove.ts.md)
- [`packages/agent-factory/src/wave/wave-declare.ts`](../wave/wave-declare.ts.md)
- [`packages/agent-factory/src/wave/wave-fixes.ts`](../wave/wave-fixes.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-plans.ts`](../actions/actions-plans.ts.md)
- [`packages/agent-factory/src/plan/plan-stage.ts`](plan-stage.ts.md)
- [`packages/agent-factory/src/views/plan-card.ts`](../views/plan-card.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LandingScope`](#interface-LandingScope) | type | ×1 | ×1 | What a landing covers first: the ids of the waves no earlier landing covered, and their owner entries it appended. | `packages/agent-factory/src/plan/plan-landing.ts:45` |
| [`PLAN_FIX_WAVES`](#interface-PLAN_FIX_WAVES) | constant | ×1 | ×1 | How many fix waves a plan's landing stops declare; past it a stop fails the landing. | `packages/agent-factory/src/plan/plan-landing.ts:102` |
| [`PlanLanding`](#interface-PlanLanding) | interface | ×1 | ×2 | What `plans.finish` answers: landed (`alreadyLanded`, `push`), waiting for its `proof` or for the target checkout's… | `packages/agent-factory/src/plan/plan-landing.ts:85-95` |
| [`finishPlan`](#interface-finishPlan) | function | ×1 | ×1 | Lands the central branch into the plan's target branch with the waves' landing (`mergeTask`): its tip proven green… | `packages/agent-factory/src/plan/plan-landing.ts:70-79` |
| [`LandingCaller`](#interface-LandingCaller) | interface | ×0 | ×0 | What a landing needs of its caller: whom it reports to, and the plan's report and card, which lie above plan. | `packages/agent-factory/src/plan/plan-landing.ts:58-63` |
| [`newlyCoveredWaves`](#interface-newlyCoveredWaves) | function | ×0 | ×0 | The waves a landing covers first: those declared after the plan's landing before. `plan` is the state read before this… | `packages/agent-factory/src/plan/plan-landing.ts:52-55` |

<a id="interface-LandingScope"></a>

**`LandingScope`** · `packages/agent-factory/src/plan/plan-landing.ts:45` · type · ×1 files · ×1 uses

```ts
export type LandingScope
```

What a landing covers first: the ids of the waves no earlier landing covered, and their owner entries it appended.

<a id="interface-PLAN_FIX_WAVES"></a>

**`PLAN_FIX_WAVES`** · `packages/agent-factory/src/plan/plan-landing.ts:102` · constant · ×1 files · ×1 uses

```ts
export const PLAN_FIX_WAVES
```

How many fix waves a plan's landing stops declare; past it a stop fails the landing.

<a id="interface-PlanLanding"></a>

**`PlanLanding`** · `packages/agent-factory/src/plan/plan-landing.ts:85-95` · interface · ×1 files · ×2 uses

```ts
export interface PlanLanding
```

What `plans.finish` answers: landed (`alreadyLanded`, `push`), waiting for its `proof` or for the target checkout's
uncommitted files it collides with (`checkoutCollides`), or handed to its `fixWave`.

<a id="interface-finishPlan"></a>

**`finishPlan`** · `packages/agent-factory/src/plan/plan-landing.ts:70-79` · function · ×1 files · ×1 uses

```ts
export async function finishPlan(plan: string, caller: LandingCaller): Promise<PlanLanding>
```

Lands the central branch into the plan's target branch with the waves' landing (`mergeTask`): its tip proven green
first (`baseProof`). A central branch holding the target fast-forwards it; one behind gets the target merged in, which
the merge gates then run on. Then removes the waves' review worktrees.

<a id="interface-LandingCaller"></a>

**`LandingCaller`** · `packages/agent-factory/src/plan/plan-landing.ts:58-63` · interface · ×0 files · ×0 uses

```ts
export interface LandingCaller
```

What a landing needs of its caller: whom it reports to, and the plan's report and card, which lie above plan.

<a id="interface-newlyCoveredWaves"></a>

**`newlyCoveredWaves`** · `packages/agent-factory/src/plan/plan-landing.ts:52-55` · function · ×0 files · ×0 uses

```ts
export function newlyCoveredWaves(plan: PlanState, waves: readonly WaveFile[]): WaveFile[]
```

The waves a landing covers first: those declared after the plan's landing before. `plan` is the state read before
this landing; a landing waits for all of the plan's waves to be final, so the one before covered each wave declared
until then.
