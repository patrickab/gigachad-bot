# `packages/agent-factory/src/plan/plan-approval.ts`

Turns an approved plan into work once its turn comes: its stores, a wave per specification and changed goals.

Approving a plan in the brainstorm means: start when its turn comes. This step is safe to repeat and runs after the user or the supervisor adds or edits a plan or specification, after the architect, after each finished plan wave and after a landing; each run starts whatever has become possible since and completes a start that was cut off. It also carries out the user's own brainstorm edits.

Consumes:
- The approved plan record and its specifications; their `from` links within the plan are the build order
- The refusals of a start, decided in `plan-startable.ts`, and the plan's standing (`plan-standing.ts`), which says whether the plans it waits for have landed and whether a started plan is still being built
- The lock on plan records in `brainstorm.ts`, which writes of links, approvals and names also take
- The architect's state and contracts per plan store
- The specifications each wave serves now, from its fold: `waves.update` may have changed the declared ones
- The merged commits of waves in other repositories, which become a dependent wave's dependencies
- repo-map's note states, measured once as input facts when a store is created

Provides:
- One plan store per repository and a wave for each specification no wave serves yet, declared once those it builds on allow it
- What an approved plan waits for, when its links hold it back
- The refusal of an edit to a specification whose wave is reviewing, merging or merged, and of moving one with a wave to another plan name; a cancelled wave refuses neither
- The refusal to delete a started plan that is running or stuck
- The refusal of changes to another brainstorm session's records, except parking or unparking an idea or a plan and purging an idea
- One note to the supervisor per stuck state, when specifications can get no wave and nothing of the plan runs; none while the plan has no wave or an architect is pending

Invariants:
- The plan record names its stores before any store, branch or wave of the start exists; every plan-level refusal comes before that
- From reading the plan record to naming its stores the plan records lock is held; inside it no plan may be added and neither links, approval nor name written, since the lock is not reentrant
- A plan's deletion is judged and written under the same lock, so no start comes in between
- A wave's dependency commits are fixed when it is declared
- Goals are rendered by one function at declaration and update: any difference between the two would change open waves' goals for no reason
- One approval of a plan at a time, across processes

State:
- The claim on a plan's stores in its record's `factory_plans`
- Push outcomes per commit in the plan store's `run/pushes/`, so a commit of a plan's central branch is pushed only once; a refused push is not kept, so the next goal render of a wave that still takes a goal pushes again
- The approval lock in `<factory home>/locks/`

Facts:
- A wave's goal follows only specifications it was declared for: one given to it later by `waves.update` is a link only, so its text and later edits do not reach that wave's goal
- An open wave whose specification was unlinked and given to no other wave keeps its tag's branch, so declaring that specification's wave again is refused and the approval fails
- A named store without a plan log, a wave's central branch without a wave and a wave with no event and no runner are what a cut-off start leaves; the next call replaces or starts them
- A refusal of the plan's own is raised even when the plan would have to wait
- Within a repository a dependent wave is declared at once and ordered by `after`; across repositories it waits until the other wave has merged
- A cancelled wave still counts as its specification's wave unless another serves it: the specification gets no new one here
- A specification whose repository no longer resolves passes every edit, so its path can be corrected
- A brainstorm write is kept even when the plan then fails to start; `brainstorm.call` says so when the failure is a `FactoryError` and passes any other error on as it is
- A failure to measure the input facts is logged as a tool failure and never fails the approval

## Directory

- [`packages/agent-factory/src/plan/`](../plan.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/card.ts`](../base/card.ts.md)
- [`packages/agent-factory/src/base/config.ts`](../base/config.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/home.ts`](../base/home.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](../base/lock.ts.md)
- [`packages/agent-factory/src/base/release-call.ts`](../base/release-call.ts.md)
- [`packages/agent-factory/src/base/release-roots.ts`](../base/release-roots.ts.md)
- [`packages/agent-factory/src/base/run-facts.ts`](../base/run-facts.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/central/central.ts`](../central/central.ts.md)
- [`packages/agent-factory/src/plan/architect.ts`](architect.ts.md)
- [`packages/agent-factory/src/plan/brainstorm.ts`](brainstorm.ts.md)
- [`packages/agent-factory/src/plan/plan-standing.ts`](plan-standing.ts.md)
- [`packages/agent-factory/src/plan/plan-startable.ts`](plan-startable.ts.md)
- [`packages/agent-factory/src/plan/plan-state.ts`](plan-state.ts.md)
- [`packages/agent-factory/src/plan/plan-store.ts`](plan-store.ts.md)
- [`packages/agent-factory/src/task/land-hook.ts`](../task/land-hook.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/wave/wave-declare.ts`](../wave/wave-declare.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)
- [`packages/agent-factory/src/wave/wave-update.ts`](../wave/wave-update.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-brainstorm.ts`](../actions/actions-brainstorm.ts.md)
- [`packages/agent-factory/src/actions/actions-plans.ts`](../actions/actions-plans.ts.md)
- [`packages/agent-factory/src/actions/brainstorm-session.ts`](../actions/brainstorm-session.ts.md)
- [`packages/agent-factory/src/plan/architect-runner.ts`](architect-runner.ts.md)
- [`packages/agent-factory/src/plan/plan-due.ts`](plan-due.ts.md)
- [`packages/agent-factory/src/plan/plan-landing.ts`](plan-landing.ts.md)
- [`packages/agent-factory/src/plan/plan-stage.ts`](plan-stage.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`startApprovedPlan`](#interface-startApprovedPlan) | function | ×6 | ×7 | Starts the approved plan `planName` of `brainstormRepo`'s brainstorm in the current release: its plan stores, the waves… | `packages/agent-factory/src/plan/plan-approval.ts:426-429` |
| [`approvalPlanName`](#interface-approvalPlanName) | function | ×1 | ×1 | The plan name a written plan or specification item belongs to; undefined for any other record or a purge. | `packages/agent-factory/src/plan/plan-approval.ts:488-491` |
| [`performUserCall`](#interface-performUserCall) | function | ×1 | ×1 | `brainstorm.call`: one op of the user's schema on `record`, then the approval of a written plan or specification. | `packages/agent-factory/src/plan/plan-approval.ts:529-560` |
| [`requireSpecificationEditable`](#interface-requireSpecificationEditable) | function | ×1 | ×1 | Throws `refused` when `changes` may not be written to the specification `id`: its wave takes no new goal any more… | `packages/agent-factory/src/plan/plan-approval.ts:189-201` |

<a id="interface-startApprovedPlan"></a>

**`startApprovedPlan`** · `packages/agent-factory/src/plan/plan-approval.ts:426-429` · function · ×6 files · ×7 uses

```ts
export async function startApprovedPlan(brainstormRepo: string, planName: string, context: { origin?: string; env?: RunnerEnv }): Promise<PlanStart>
```

Starts the approved plan `planName` of `brainstormRepo`'s brainstorm in the current release: its plan stores, the
waves its specifications may have now, and their changed goals on the waves they have. A plan whose links are not all
fulfilled does not start. Idempotent; a repeated call completes a start that was cut off.

<a id="interface-approvalPlanName"></a>

**`approvalPlanName`** · `packages/agent-factory/src/plan/plan-approval.ts:488-491` · function · ×1 files · ×1 uses

```ts
export function approvalPlanName(record: string, item: Item | null): string | undefined
```

The plan name a written plan or specification item belongs to; undefined for any other record or a purge.

<a id="interface-performUserCall"></a>

**`performUserCall`** · `packages/agent-factory/src/plan/plan-approval.ts:529-560` · function · ×1 files · ×1 uses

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
- `started` is null for a plan its links hold back: it stays approved and starts once they are fulfilled
- A plan that fails to start after the write keeps the item written; the error says so

<a id="interface-requireSpecificationEditable"></a>

**`requireSpecificationEditable`** · `packages/agent-factory/src/plan/plan-approval.ts:189-201` · function · ×1 files · ×1 uses

```ts
export async function requireSpecificationEditable(brainstorm: Brainstorm, id: string, changes: Record<string, unknown> | undefined): Promise<void>
```

Throws `refused` when `changes` may not be written to the specification `id`: its wave takes no new goal any more
(reviewing, merging, merged), or they move it to another plan although it has a wave. A cancelled wave refuses nothing.
