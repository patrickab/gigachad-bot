# `packages/agent-factory/src/plan/plan-approval.ts`

Turns an approved plan into work: its stores, a wave per specification and changed goals.

Approving a plan in the brainstorm starts it, whatever other plans do; a specification that needs the result of another waits as a queued wave. This step is safe to repeat and runs after the user or the supervisor adds or edits a plan or specification, after the architect, after a batch of link changes, after each finished plan wave, after a landing and for each due plan; each run starts whatever has become possible since and completes a start that was cut off. It also carries out the user's own brainstorm edits.

Consumes:
- The approved plan record and its specifications with their links (`goalLinksOf`), and how far each linked one is (`wave-links.ts`)
- The refusals of a start, decided in `plan-startable.ts`, and the plan's standing (`plan-standing.ts`), which says whether a plan landed and whether a started one is still being built
- The lock on plan records in `brainstorm.ts`, which writes of approvals and names also take
- The architect's state, contracts and `reads` per plan store
- The specifications each wave serves now, from its fold: `waves.update` may have changed the declared ones
- The merged commits of waves in other repositories, and the dependencies of the waves a goal builds on in its own, which become the new wave's dependencies
- repo-map's note states, measured once as input facts when a store is created

Provides:
- One plan store per repository and a wave for each specification no wave serves yet, declared at once and queued when it has a link; only an upstream in another repository must have merged first, also one reached only through goals of the same repository without a wave
- A new wave gets the contracts and `reads` the architect named for its specification
- The refusal of an edit to a specification whose wave is reviewing, merging or merged, and of moving one with a wave to another plan name; a cancelled wave refuses neither, and an edit of `after` alone passes until the plan has landed
- The refusal to delete a started plan that neither landed nor was cancelled
- The refusal of changes to another brainstorm session's records, except parking or unparking an idea or a plan and purging an idea
- One note to the supervisor per stuck state, when specifications can get no wave behind a cancelled one of another repository and nothing of the plan runs; none while the plan has no wave or an architect is pending
- A stored target for a plan approved without one, when its store in the brainstorm's repository is yet to be made

Invariants:
- The plan record names its stores before any store, branch or wave of the start exists; every plan-level refusal comes before that
- While the stores are claimed the plan records lock is held; inside it no plan may be added and neither approval nor name written, since the lock is not reentrant
- A plan's deletion is judged and written under the same lock, so no start comes in between
- A wave's dependency commits are fixed when it is declared
- Goals are rendered by one function at declaration and update: any difference between the two would change open waves' goals for no reason
- One approval of a plan at a time, across processes
- A wave is recorded only after a look under the plan-records lock that its goal is still in the plan with the links the start read; a changed goal is left out and the next start declares it

State:
- The claim on a plan's stores in its record's `factory_plans`, written together with a `target` the record lacks
- Push outcomes per commit in the plan store's `run/pushes/`, so a commit of a plan's central branch is pushed only once; a refused push is not kept, so the next goal render of a wave that still takes a goal pushes again
- The approval lock in `<factory home>/locks/`

Facts:
- A wave's goal follows only specifications it was declared for: one given to it later by `waves.update` is a link only, so its text and later edits do not reach that wave's goal
- An open wave whose specification was unlinked and given to no other wave keeps its tag's branch, so declaring that specification's wave again is refused and the approval fails
- A named store without a plan log, a wave's central branch without a wave and a wave with no event and no runner are what a cut-off start leaves; the next call replaces or starts them
- A declared wave stores no upstreams, only that it is queued: they follow from the goals' links on each look
- Two upstreams in the same other repository whose merge commits diverged, e.g. in two plans, fail the start: a wave gets one commit per repository
- `waitsFor` in the answer is always null; callers of an earlier release read anything else as a plan that did not start
- A cancelled wave still counts as its specification's wave unless another serves it: the specification gets no new one here
- A specification whose repository no longer resolves passes every edit, so its path can be corrected
- A brainstorm write is kept even when the plan then fails to start; `brainstorm.call` says so when the failure is a `FactoryError` and passes any other error on as it is
- A failure to measure the input facts is logged as a tool failure and never fails the approval
- An edit of `after` is refused while the plan's standing is `done`; a later wave that reopens the plan makes it possible again

## Directory

- [`packages/agent-factory/src/plan/`](../plan.md)

## Imports

- [`packages/agent-factory/src/agents/tool-server.ts`](../agents/tool-server.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/card.ts`](../base/card.ts.md)
- [`packages/agent-factory/src/base/config.ts`](../base/config.ts.md)
- [`packages/agent-factory/src/base/engine.ts`](../base/engine.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/home.ts`](../base/home.ts.md)
- [`packages/agent-factory/src/base/job.ts`](../base/job.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](../base/lock.ts.md)
- [`packages/agent-factory/src/base/release-call.ts`](../base/release-call.ts.md)
- [`packages/agent-factory/src/base/release-roots.ts`](../base/release-roots.ts.md)
- [`packages/agent-factory/src/base/run-facts.ts`](../base/run-facts.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/central-worktree/central.ts`](../central-worktree/central.ts.md)
- [`packages/agent-factory/src/plan/architect.ts`](architect.ts.md)
- [`packages/agent-factory/src/plan/brainstorm.ts`](brainstorm.ts.md)
- [`packages/agent-factory/src/plan/plan-notes.ts`](plan-notes.ts.md)
- [`packages/agent-factory/src/plan/plan-standing.ts`](plan-standing.ts.md)
- [`packages/agent-factory/src/plan/plan-startable.ts`](plan-startable.ts.md)
- [`packages/agent-factory/src/plan/plan-state.ts`](plan-state.ts.md)
- [`packages/agent-factory/src/plan/plan-store.ts`](plan-store.ts.md)
- [`packages/agent-factory/src/plan/plan-supervisors.ts`](plan-supervisors.ts.md)
- [`packages/agent-factory/src/task/land-hook.ts`](../task/land-hook.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/wave-graph/goal-links.ts`](../wave-graph/goal-links.ts.md)
- [`packages/agent-factory/src/wave-graph/upstreams.ts`](../wave-graph/upstreams.ts.md)
- [`packages/agent-factory/src/wave/wave-cancel.ts`](../wave/wave-cancel.ts.md)
- [`packages/agent-factory/src/wave/wave-declare.ts`](../wave/wave-declare.ts.md)
- [`packages/agent-factory/src/wave/wave-links.ts`](../wave/wave-links.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)
- [`packages/agent-factory/src/wave/wave-update.ts`](../wave/wave-update.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-brainstorm.ts`](../actions/actions-brainstorm.ts.md)
- [`packages/agent-factory/src/actions/actions-plans.ts`](../actions/actions-plans.ts.md)
- [`packages/agent-factory/src/actions/brainstorm-session.ts`](../actions/brainstorm-session.ts.md)
- [`packages/agent-factory/src/plan/architect-runner.ts`](architect-runner.ts.md)
- [`packages/agent-factory/src/plan/graph-apply.ts`](graph-apply.ts.md)
- [`packages/agent-factory/src/plan/plan-due.ts`](plan-due.ts.md)
- [`packages/agent-factory/src/plan/plan-landing.ts`](plan-landing.ts.md)
- [`packages/agent-factory/src/plan/plan-stage.ts`](plan-stage.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`startApprovedPlan`](#interface-startApprovedPlan) | function | ×7 | ×8 | Starts the approved plan `planName` of `brainstormRepo`'s brainstorm in the current release: its plan stores, the waves… | `packages/agent-factory/src/plan/plan-approval.ts:458-461` |
| [`approvalPlanName`](#interface-approvalPlanName) | function | ×1 | ×1 | The plan name a written plan or specification item belongs to; undefined for any other record or a purge. | `packages/agent-factory/src/plan/plan-approval.ts:555-558` |
| [`requireSpecificationEditable`](#interface-requireSpecificationEditable) | function | ×1 | ×1 | Throws `refused` when `changes` may not be written to the specification `id`: | `packages/agent-factory/src/plan/plan-approval.ts:221-241` |
| [`stopPlan`](#interface-stopPlan) | function | ×1 | ×1 | Stops the started plan `planId`: its open waves are cancelled and it is an unapproved plan again (`plans.stop`). | `packages/agent-factory/src/plan/plan-approval.ts:625-651` |
| [`performUserCall`](#interface-performUserCall) | function | ×0 | ×0 | `brainstorm.call`: one op of the user's schema on `record`, then the approval of a written plan or specification. | `packages/agent-factory/src/plan/plan-approval.ts:672-702` |

<a id="interface-startApprovedPlan"></a>

**`startApprovedPlan`** · `packages/agent-factory/src/plan/plan-approval.ts:458-461` · function · ×7 files · ×8 uses

```ts
export async function startApprovedPlan(brainstormRepo: string, planName: string, context: { origin?: string; env?: RunnerEnv }): Promise<PlanStart>
```

Starts the approved plan `planName` of `brainstormRepo`'s brainstorm in the current release: its plan stores, the
waves its specifications may have now, and their changed goals on the waves they have. Idempotent; a repeated call
completes a start that was cut off.

<a id="interface-approvalPlanName"></a>

**`approvalPlanName`** · `packages/agent-factory/src/plan/plan-approval.ts:555-558` · function · ×1 files · ×1 uses

```ts
export function approvalPlanName(record: string, item: Item | null): string | undefined
```

The plan name a written plan or specification item belongs to; undefined for any other record or a purge.

<a id="interface-requireSpecificationEditable"></a>

**`requireSpecificationEditable`** · `packages/agent-factory/src/plan/plan-approval.ts:221-241` · function · ×1 files · ×1 uses

```ts
export async function requireSpecificationEditable(brainstorm: Brainstorm, id: string, changes: Record<string, unknown> | undefined): Promise<void>
```

Throws `refused` when `changes` may not be written to the specification `id`:
- They set its links (`after`) although its plan landed; before that, links alone are taken whatever stage its wave is in
- Its wave takes no new goal any more (reviewing, merging, merged), or they move it to another plan although it has a
  wave: `applyGraph` alone holds the locks that move one with an unstarted wave. A cancelled wave refuses nothing

<a id="interface-stopPlan"></a>

**`stopPlan`** · `packages/agent-factory/src/plan/plan-approval.ts:625-651` · function · ×1 files · ×1 uses

```ts
export async function stopPlan(brainstorm: Brainstorm, planId: string, env: RunnerEnv | undefined): Promise<{ cancelled: string[] }>
```

Stops the started plan `planId`: its open waves are cancelled and it is an unapproved plan again (`plans.stop`).
- Merged waves and every branch stay; the next approval goes on from them, with new waves for the other goals
- A plan that landed before and was reopened stays landed: only its open waves are cancelled
- Refused while the plan has not started or has landed, `busy` while it is landing

<a id="interface-performUserCall"></a>

**`performUserCall`** · `packages/agent-factory/src/plan/plan-approval.ts:672-702` · function · ×0 files · ×0 uses

```ts
export async function performUserCall(
  brainstorm: Brainstorm,
  record: BrainstormRecordName,
  call: UserBrainstormCall,
  context: { origin: string; env?: RunnerEnv },
): Promise<{ item: Item | null; started: PlanStart | null }>
```

`brainstorm.call`: one op of the user's schema on `record`, then the approval of a written plan or specification.
- `brainstorm` writes as the calling session `context.origin`: an add belongs to it, an edit adopts a record without owner
- An edit or purge of a record of another brainstorm session is refused before the write, except parking or unparking
  an idea or a plan and purging an idea (`isOwnerHousekeeping`): the owner clears them from any session, and the
  record keeps its session
- An edit of a specification its wave does not allow (`requireSpecificationEditable`) and the purge of a plan that is
  still being built (`purgePlan`) are refused before the write
- A plan that fails to start after the write keeps the item written; the error says so
