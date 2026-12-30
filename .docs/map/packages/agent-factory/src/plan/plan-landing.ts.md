# `packages/agent-factory/src/plan/plan-landing.ts`

Lands a finished plan: brings its branch to the target once its checks pass, or starts a wave to fix what stops it.

A plan's waves merge into a central branch of the plan; this is the step that brings that branch to the repository's target branch. It syncs with the target, has the checks proven, lands one commit per merged wave that served a goal with a merge commit above them, records who made those commits, then writes the plan's report and owner notes, tells the supervisor and starts specifications and other plans that waited. What stops it, such as a conflict or a failing check, becomes a fix wave instead of an error where possible; a missing commit message of the plan is refused, a conflict in a protected file fails, and a landing whose process died after the target moved is finished by the next call.

Consumes:
- The plan's waves, all of them merged or cancelled, and a merged wave for each of its specifications in this repository
- The plan record's commit title and body, for the topmost commit
- Each merged wave's commit message (`wave/wave-review.ts`), for the goal commits, and its title, merge record and authors
- The proof of the central branch's tip: a recorded run of the gates
- The shared landing of central branches (`central-worktree/land.ts`) under a plan's rules, which also tells the branches below the target and does the push and the `after_land` hooks
- The record of landed commits (`base/landed-commits.ts`)
- The plan store's cross-repository dependencies, linked for the proof and the merge gates
- The plan report and the plan card, bound by `landPlanStore` (`views/plan-card.ts`) because they lie above this tier
- The fix wave for a conflict with the target (`plan-fix-waves.ts`), which a sync may have declared already
- How far the waves are that the plan's goals link to, also of other plans (`wave/wave-links.ts`)

Provides:
- The answer of `plans.finish`: landed, waiting for a proof, waiting for the target's checkout, or handed to a fix wave
- The commits on the target: one per merged wave with a goal that this landing covers first (that wave's commit message), above them one merge commit with the plan's message
- The message of the plan's merge commit, the same in each of its repositories, and the refusal while the plan record holds none
- A record of who made each goal commit and the topmost one; a goal commit's originals leave out commits the target already had, such as those of another plan's linked goal
- One changelog entry per merged wave the landing covers first, in the order they merged, naming its goal commit
- A push, unless the repository sets `push: false`, and the repository's `after_land` hooks after a landing that moved the target, also when that landing was interrupted
- The start of the plans that are due once the store has landed, also when a later step of the call failed

Invariants:
- One landing per plan store at a time, across processes; the plan's state is read under that lock, and due plans start outside it
- The landing's intent is written right before the target moves and removed after the last step, so a step after the move must be safe to call again or ask whether it happened
- The time a landing read its waves is taken before the read and kept in the intent: an interrupted landing covers no wave declared since
- The target is merged into the central branch and never rebased onto: other repositories pin its commits, and the branch stays on its own last commit
- At most three fix waves per plan store for stops other than a conflict with the target; after that such a stop fails the landing. A conflict gets one per commit of the target, whatever the count
- Fix waves are declared by the running code, not through `startInRelease`: `waves.start` takes no wave that repairs the plan's branch
- The commit a fix wave of uncommitted worktree changes starts on never holds factory.yaml with markers, since the wave and its task read their settings there: in conflict it is the synced central tip's version whole
- A conflict in a protected file fails the landing before the central branch, its worktree or a ref changes: a fix task could not touch the file

State:
- `landed` and `landing_failed` events in the plan's log, and the intent file of a landing in progress beside it
- Uncommitted worktree changes that stop a sync are kept under `refs/factory/plans/<plan>/worktree-<n>` when a fix wave takes them; without one they stay in the worktree
- The full output of a failed merge gate in `<factory home>/landings/`, when a fix wave takes it

Facts:
- A plan without a commit message is refused before the target is synced or proven, without a `landing_failed`; the supervisor is told once, and writing the message lets the plan land by itself
- A fix wave's title and the markers commit's subject are fixed conventional titles, without plan or path names: they can reach the repository's history
- A goal commit holds the plan's branch right before the next goal's wave merged, with the target merged in: waves without a goal are in the goal commit before them, those ahead of the first goal in the first one; a plan without goal waves lands as one commit
- While a link of the plan's goals holds the landing back the call is refused naming the waves, without a `landing_failed`: recorded, the plan's end would count as handled and the plan would not land by itself later. A plan whose landing covers all its waves, and an interrupted landing, skip this check
- An interrupted landing is finished before anything else is checked, so also while a later wave of the plan is open; a sandbox call only answers its commit
- A step that throws ends the landing and removes its intent: only a killed process is resumed
- An `after_merge` hook that was running when the process died is not run again
- That owner notes were appended is told by the file's size and time against the stamp in the intent: a hand edit between the crash and the resume reads as appended
- Waiting landings finish by themselves: when the proof ends it pokes the runner of an ended wave of the plan, which calls again, and a wave runner whose landing met a blocked checkout keeps trying; a `plans.finish` called by hand leaves no such runner behind
- Uncommitted files of the target's checkout that collide make the landing wait: nothing moves, and the supervisor is told once per central tip
- The fix of uncommitted worktree changes moves the central branch to a commit that holds conflict markers; a conflict with the target leaves the central branch as it is, the fix wave's task starts on the markers
- Declaring a fix wave also records `landing_failed`, so that the plan's end counts as handled
- A fix wave for a stop other than a conflict starts at once, without `after` or a base proof; the plan still needs a merged wave, else such a stop fails the landing
- A red proof of the tip goes to a fix wave without being proven again; once no fix wave is left the landing fails and asks for `gates.prove`, except that a failure of the environment is proven anew, the plan landing once it passes
- The landed commits are recorded before the follow-up; a failed record, map render, report or owner notes is only told in the landing note, while a failed after-land hook start throws although the plan has landed, and skips its report, card and notes
- When the tip is on the target already and no intent stands for it, no report, card or push follows
- A tip that is the last landing's commit or that commit's last parent (the branch's last commit, as the factory's git shows it) gained nothing since: the landing commit is recorded and answered again, never the tip. Any other tip already on the target is recorded as only found on the target: its gates did not run, so it still needs a proof
- Uncommitted worktree changes are checked against protection on a merge computed without the worktree; the sync after its reset takes the same target commit, so the check holds for it
- A conflict whose fix wave ended without bringing the target's commit in, e.g. cancelled, fails the landing for that same commit

## Directory

- [`packages/agent-factory/src/plan/`](../plan.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/card.ts`](../base/card.ts.md)
- [`packages/agent-factory/src/base/config.ts`](../base/config.ts.md)
- [`packages/agent-factory/src/base/dependency-checkouts.ts`](../base/dependency-checkouts.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/home.ts`](../base/home.ts.md)
- [`packages/agent-factory/src/base/landed-commits.ts`](../base/landed-commits.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](../base/lock.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/central-worktree/central.ts`](../central-worktree/central.ts.md)
- [`packages/agent-factory/src/plan/brainstorm.ts`](brainstorm.ts.md)
- [`packages/agent-factory/src/plan/owner-notes.ts`](owner-notes.ts.md)
- [`packages/agent-factory/src/plan/plan-approval.ts`](plan-approval.ts.md)
- [`packages/agent-factory/src/plan/plan-due.ts`](plan-due.ts.md)
- [`packages/agent-factory/src/plan/plan-fix-waves.ts`](plan-fix-waves.ts.md)
- [`packages/agent-factory/src/plan/plan-notes.ts`](plan-notes.ts.md)
- [`packages/agent-factory/src/plan/plan-state.ts`](plan-state.ts.md)
- [`packages/agent-factory/src/plan/plan-store.ts`](plan-store.ts.md)
- [`packages/agent-factory/src/plan/sync-facts.ts`](sync-facts.ts.md)
- [`packages/agent-factory/src/task/commitmsg.ts`](../task/commitmsg.ts.md)
- [`packages/agent-factory/src/task/landing-commit.ts`](../task/landing-commit.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/task/merge.ts`](../task/merge.ts.md)
- [`packages/agent-factory/src/task/state.ts`](../task/state.ts.md)
- [`packages/agent-factory/src/wave-graph/upstreams.ts`](../wave-graph/upstreams.ts.md)
- [`packages/agent-factory/src/wave/wave-declare.ts`](../wave/wave-declare.ts.md)
- [`packages/agent-factory/src/wave/wave-fixes.ts`](../wave/wave-fixes.ts.md)
- [`packages/agent-factory/src/wave/wave-links.ts`](../wave/wave-links.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-review.ts`](../wave/wave-review.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](../wave/wave-views.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-plans.ts`](../actions/actions-plans.ts.md)
- [`packages/agent-factory/src/plan/plan-stage.ts`](plan-stage.ts.md)
- [`packages/agent-factory/src/views/plan-card.ts`](../views/plan-card.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LandPlanStore`](#interface-LandPlanStore) | type | ×2 | ×4 | `finishPlan` with the plan's report and card bound (`landPlanStore`, `views/plan-card.ts`), as the plan stage is handed… | `packages/agent-factory/src/plan/plan-landing.ts:94` |
| [`LandingScope`](#interface-LandingScope) | type | ×1 | ×1 | What a landing covers first: the ids of the waves no earlier landing covered, and their owner entries it appended. | `packages/agent-factory/src/plan/plan-landing.ts:83` |
| [`MissingPlanMessageError`](#interface-MissingPlanMessageError) | class | ×1 | ×1 | The refusal of a landing whose plan has no commit message. | `packages/agent-factory/src/plan/plan-landing.ts:144-148` |
| [`PLAN_FIX_WAVES`](#interface-PLAN_FIX_WAVES) | constant | ×1 | ×1 | How many fix waves a plan's landing stops declare, those for conflicts with the target not counted; past it a stop… | `packages/agent-factory/src/plan/plan-landing.ts:240` |
| [`PlanLanding`](#interface-PlanLanding) | interface | ×1 | ×1 | What `plans.finish` answers: landed (`alreadyLanded`, `push`), waiting for its `proof` or for the target checkout's… | `packages/agent-factory/src/plan/plan-landing.ts:120-130` |
| [`finishPlan`](#interface-finishPlan) | function | ×1 | ×1 | Lands the central branch on the plan's target with `landCentral`: its tip proven green first (`proveCentral`). A… | `packages/agent-factory/src/plan/plan-landing.ts:100-114` |
| [`LandingCaller`](#interface-LandingCaller) | interface | ×0 | ×0 | What a landing needs of its caller: whom it reports to, and the plan's report and card, which lie above plan. | `packages/agent-factory/src/plan/plan-landing.ts:86-91` |
| [`planCommitMessage`](#interface-planCommitMessage) | function | ×0 | ×0 | The message of the plan's merge commit, the same in each of its repositories; throws `MissingPlanMessageError` while… | `packages/agent-factory/src/plan/plan-landing.ts:151-156` |

<a id="interface-LandPlanStore"></a>

**`LandPlanStore`** · `packages/agent-factory/src/plan/plan-landing.ts:94` · type · ×2 files · ×4 uses

```ts
export type LandPlanStore
```

`finishPlan` with the plan's report and card bound (`landPlanStore`, `views/plan-card.ts`), as the plan stage is handed it.

<a id="interface-LandingScope"></a>

**`LandingScope`** · `packages/agent-factory/src/plan/plan-landing.ts:83` · type · ×1 files · ×1 uses

```ts
export type LandingScope
```

What a landing covers first: the ids of the waves no earlier landing covered, and their owner entries it appended.

<a id="interface-MissingPlanMessageError"></a>

**`MissingPlanMessageError`** · `packages/agent-factory/src/plan/plan-landing.ts:144-148` · class · ×1 files · ×1 uses

```ts
export class MissingPlanMessageError extends FactoryError
```

The refusal of a landing whose plan has no commit message.

<a id="interface-PLAN_FIX_WAVES"></a>

**`PLAN_FIX_WAVES`** · `packages/agent-factory/src/plan/plan-landing.ts:240` · constant · ×1 files · ×1 uses

```ts
export const PLAN_FIX_WAVES
```

How many fix waves a plan's landing stops declare, those for conflicts with the target not counted; past it a stop fails the landing.

<a id="interface-PlanLanding"></a>

**`PlanLanding`** · `packages/agent-factory/src/plan/plan-landing.ts:120-130` · interface · ×1 files · ×1 uses

```ts
export interface PlanLanding
```

What `plans.finish` answers: landed (`alreadyLanded`, `push`), waiting for its `proof` or for the target checkout's
uncommitted files it collides with (`checkoutCollides`), or handed to its `fixWave`.

<a id="interface-finishPlan"></a>

**`finishPlan`** · `packages/agent-factory/src/plan/plan-landing.ts:100-114` · function · ×1 files · ×1 uses

```ts
export async function finishPlan(plan: string, caller: LandingCaller): Promise<PlanLanding>
```

Lands the central branch on the plan's target with `landCentral`: its tip proven green
first (`proveCentral`). A central branch behind the target gets it merged in, which the merge gates then run on.

<a id="interface-LandingCaller"></a>

**`LandingCaller`** · `packages/agent-factory/src/plan/plan-landing.ts:86-91` · interface · ×0 files · ×0 uses

```ts
export interface LandingCaller
```

What a landing needs of its caller: whom it reports to, and the plan's report and card, which lie above plan.

<a id="interface-planCommitMessage"></a>

**`planCommitMessage`** · `packages/agent-factory/src/plan/plan-landing.ts:151-156` · function · ×0 files · ×0 uses

```ts
export async function planCommitMessage(plan: PlanState): Promise<CommitMessage>
```

The message of the plan's merge commit, the same in each of its repositories; throws `MissingPlanMessageError` while its record holds none.
