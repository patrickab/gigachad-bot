# `packages/agent-factory/src/plan/plan-stage.ts`

What happens to a plan when one of its waves ends: start what became possible, or land the finished plan.

A plan can span several repositories, each with its own store, and lands as a whole. After every finished wave the wave runner calls this step, which runs the plan's approval, finishes a landing whose process died, decides whether everything is merged, and lands the stores in the order they build on each other. Whatever came of that, it then starts the other plans of the brainstorm that are due.

Consumes:
- The plan's approval and its landing order over all repositories
- The start of due plans, which never throws
- The landing of one store (`landPlanStore`), handed down by the wave runner because the plan's report and card lie above this tier
- How far the waves are that the plan's goals link to, also of other plans (`wave/wave-links.ts`)

Provides:
- Whether the runner must keep trying: true only while uncommitted files of the target's checkout block a landing
- A sync of the plan's target once a fix wave for a conflict ended while other waves are open: the target may have moved to a next conflict meanwhile

Invariants:
- This step starts no landing until every wave of the plan is final and every specification, in every repository, has a merged wave; `plans.finish` called by hand looks at its own store alone
- An interrupted landing is finished before that check, also of a store that counts as landed or has a later wave open
- The approval runs first, so that a wave it declares keeps the plan open
- The plan's dependency checkouts are removed only once every store has landed
- Due plans start last, so a cancelled or stuck plan is judged after its own approval had its turn
- While a link holds back one store that has not landed, none of the plan's stores lands, so that a plan does not stop halfway between repositories

Facts:
- A landing held back by a link leaves no record and no note. It goes on when the start of due plans, run after another plan's landing and by the backend's sweep, wakes the plan's last ended wave
- A landing refused because the plan has no commit message stops the sequence without a note from this step: the landing told the supervisor itself, and the write of the message wakes the plan again
- A landing failure recorded since the last wave ended means this end was handled already: this step starts no landing again until another wave ends
- A failed approval is noted to the supervisor and does not stop the landing decision
- A landing that waits for its proof or its fix wave pauses the sequence without a note: the end of either calls this step again
- A failed landing stops the stores after it
- The same failure to finish an interrupted landing is noted once per wave, since the sweep repeats it every few minutes

## Directory

- [`packages/agent-factory/src/plan/`](../plan.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/dependency-checkouts.ts`](../base/dependency-checkouts.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/central-worktree/central.ts`](../central-worktree/central.ts.md)
- [`packages/agent-factory/src/plan/plan-approval.ts`](plan-approval.ts.md)
- [`packages/agent-factory/src/plan/plan-due.ts`](plan-due.ts.md)
- [`packages/agent-factory/src/plan/plan-landing.ts`](plan-landing.ts.md)
- [`packages/agent-factory/src/plan/plan-notes.ts`](plan-notes.ts.md)
- [`packages/agent-factory/src/plan/plan-state.ts`](plan-state.ts.md)
- [`packages/agent-factory/src/plan/plan-store.ts`](plan-store.ts.md)
- [`packages/agent-factory/src/wave-graph/upstreams.ts`](../wave-graph/upstreams.ts.md)
- [`packages/agent-factory/src/wave/wave-links.ts`](../wave/wave-links.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)

## Imported by

- [`packages/agent-factory/src/wave/wave-runner.ts`](../wave/wave-runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`landFinishedPlan`](#interface-landFinishedPlan) | function | ×1 | ×1 | Runs the plan's approval first, so a dependent it declares keeps the plan open; a failed approval is noted and the… | `packages/agent-factory/src/plan/plan-stage.ts:51-60` |

<a id="interface-landFinishedPlan"></a>

**`landFinishedPlan`** · `packages/agent-factory/src/plan/plan-stage.ts:51-60` · function · ×1 files · ×1 uses

```ts
export async function landFinishedPlan(fold: WaveFold, landPlanStore: LandPlanStore): Promise<boolean>
```

Runs the plan's approval first, so a dependent it declares keeps the plan open; a failed approval is noted and the
landing is still decided. The plan lands once every wave of each of its stores is final, one merged, and every
specification of the plan, in every repository, has a merged wave, unless a link to another plan's wave holds it back.
Landing: `landPlanStore` lands each store not landed yet, in builds-on order, which notes its landing and runs the
approval again. A failure stops the sequence and reaches the supervisor as a note. A landing that waits for its
proof or declared the store's fix wave pauses it without a note: the proof's runner or the fix wave's final stage
pokes the plan stage again, which goes on from that store.
Once every store has landed, the plan's dependency checkouts are removed.
However the plan stands then, the brainstorm's due plans start: those behind it, or their owner is told they stay.
Answers whether a store's landing waits on uncommitted files of its target's checkout: nothing pokes it, the caller
tries again.
