# `packages/agent-factory/src/plan`

Carries a plan from its brainstorm through approval and building to landing on the repository's target branch.

A plan groups specifications that are built in parallel as waves (batches of tasks built and merged together) and land as a whole, possibly across several repositories. Per repository it has a store and a central branch, so unfinished work stays off the target branch until all of it is merged and checked. The brainstorm, the repository's shared planning records, is where the user and the supervising agent decide what to build and which plans wait for others.

An approved plan starts once every plan it is linked to has landed. `plan-standing.ts` alone judges whether a plan waits, may start, runs, landed or is stuck; the start, the owner's notes and the answers read it there. `plan-approval.ts` then creates the plan's stores and declares a wave for each specification that may start; it is safe to repeat and runs again whenever something may have become possible. A plan that asks for an architect first gets one agent turn that writes the contracts between its specifications. When a wave ends, the wave runner calls `plan-stage.ts`, which runs the approval again and, once every wave is final and every specification has a merged one, has `plan-landing.ts` merge each repository's central branch into its target; a conflict or failing check there becomes a fix wave where possible, and otherwise fails the landing. After a landing or a wave's end, and on the backend's regular sweep, `plan-due.ts` starts the waiting plans that became free and tells the owner once about those that stay behind. Meanwhile `target-sync.ts` merges target commits with passed checks into open plan branches, and those into the waves still building. State lives in the plan store's event log and in the brainstorm's record logs.

## Boundaries

- May import base, pool, agents, task and wave; those must not import it, except runner entries
- The architect, landing and wave-end steps get what they need from the tiers above (pi, actions, reports) passed in by their callers

## Where to change

- Change what refuses a plan's start, or when a plan counts as waiting, stuck or landed: `packages/agent-factory/src/plan/plan-standing.ts`, `packages/agent-factory/src/plan/plan-startable.ts`
- Change when a specification's wave may start: `packages/agent-factory/src/plan/plan-approval.ts`
- Add or change a field of ideas, questions, decisions, plans or specifications: `packages/agent-factory/src/plan/brainstorm.ts`
- Change how a source branch is merged into a plan or wave branch, or the goal text a wave gets from its specification: `packages/agent-factory/src/plan/plan-approval.ts`, `packages/agent-factory/src/plan/plan-store.ts`, `packages/agent-factory/src/plan/target-sync.ts`
- Change what counts as a green target commit or as a change that affects running work: `packages/agent-factory/src/plan/sync-facts.ts`
- Change what happens to minor review findings after a wave merges: `packages/agent-factory/src/plan/plan-points.ts`

## Parent

- [`packages/agent-factory/src/`](../src.md)

## Contents

| Name                                                 | Description |
| ---------------------------------------------------- | --- |
| [`architect-runner.ts`](plan/architect-runner.ts.md) | Background process that runs one architect turn for a plan, then lets the plan's waiting waves start. |
| [`architect.ts`](plan/architect.ts.md)               | Runs a plan's architect, the read-only agent that writes the contracts between its specifications, and logs its turns. |
| [`brainstorm-graph.ts`](plan/brainstorm-graph.ts.md) | Computes how ideas, questions, decisions, plans, waves, tasks and agents relate, with status and cost per item. |
| [`brainstorm.ts`](plan/brainstorm.ts.md)             | Stores a repository's brainstorm: its ideas, questions, decisions, plans, specifications, points and agent feedback. |
| [`feedback.ts`](plan/feedback.ts.md)                 | Keeps what agents report as having cost them time or context, filed under the plan they worked for. |
| [`owner-notes.ts`](plan/owner-notes.ts.md)           | Writes a plan's owner notes: what the person who asked for the change can now do, should know and must decide. |
| [`plan-approval.ts`](plan/plan-approval.ts.md)       | Turns an approved plan into work once its turn comes: its stores, a wave per specification and changed goals. |
| [`plan-landing.ts`](plan/plan-landing.ts.md)         | Lands a finished plan: merges its branch into the target once its checks pass, or starts a wave to fix what stops it. |
| [`plan-points.ts`](plan/plan-points.ts.md)           | Keeps a plan's list of open review remarks and hands the minor ones to tasks that fix them. |
| [`plan-stage.ts`](plan/plan-stage.ts.md)             | What happens to a plan when one of its waves ends: start what became possible, or land the finished plan. |
| [`plan-state.ts`](plan/plan-state.ts.md)             | Records what happened to a plan (declared, landed, failed to land) and answers its current state. |
| [`plan-store.ts`](plan/plan-store.ts.md)             | Creates and reads a plan's store, branch and specifications, and merges the target branch into the plan's branch. |
| [`plan-views.ts`](plan/plan-views.ts.md)             | Describes a plan's own agents, its architect and scouts, for display: status, turns, time and cost. |
| [`sync-facts.ts`](plan/sync-facts.ts.md)             | Decides whether a new target commit is safe to merge into running work, which files matter to it, and what to tell it. |
| [`target-sync.ts`](plan/target-sync.ts.md)           | Keeps plan and wave branches up to date with the branch they came from, and tells a wave when that affects its tasks. |

## Entry points

- [`packages/agent-factory/src/plan/architect-runner.ts`](plan/architect-runner.ts.md) — Architect job: `bun architect-runner.ts <store> <origin or "">`, spawned detached by the plan's approval

## Imports from

- [`packages/agent-factory/src/`](../src.md)
- [`packages/agent-factory/src/actions/`](actions.md)
- [`packages/agent-factory/src/agents/`](agents.md)
- [`packages/agent-factory/src/base/`](base.md)
- [`packages/agent-factory/src/pi/`](pi.md)
- [`packages/agent-factory/src/pool/`](pool.md)
- [`packages/agent-factory/src/task/`](task.md)
- [`packages/agent-factory/src/wave/`](wave.md)

## Imported by

- [`packages/agent-factory/scripts/`](../scripts.md)
- [`packages/agent-factory/src/actions/`](actions.md)
- [`packages/agent-factory/src/notify/`](notify.md)
- [`packages/agent-factory/src/pi/`](pi.md)
- [`packages/agent-factory/src/stats/`](stats.md)
- [`packages/agent-factory/src/task/`](task.md)
- [`packages/agent-factory/src/views/`](views.md)
- [`packages/agent-factory/src/wave/`](wave.md)
- [`packages/agent-factory/src/workspace/`](workspace.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`readPlanState`](plan/plan-state.ts.md#interface-readPlanState) | function | ×6 | ×6 | The kept fold of `store`; null when the store is no plan. | `packages/agent-factory/src/plan/plan-state.ts:60-64` |
| [`openBrainstorm`](plan/brainstorm.ts.md#interface-openBrainstorm) | function | ×3 | ×5 | The brainstorm of `repo` (its primary checkout), its store created when missing; with `origin`, each add is stamped as… | `packages/agent-factory/src/plan/brainstorm.ts:304-307` |
| [`planView`](plan/plan-views.ts.md#interface-planView) | function | ×3 | ×3 | The plan's agents of `store`, null when it has neither an architect turn nor a scout. | `packages/agent-factory/src/plan/plan-views.ts:16-18` |
| [`ARCHITECT_PLAN_ENV`](plan/architect.ts.md#interface-ARCHITECT_PLAN_ENV) | constant | ×2 | ×3 |  | `packages/agent-factory/src/plan/architect.ts:36` |
| [`ArchitectEvent`](plan/architect.ts.md#interface-ArchitectEvent) | type | ×2 | ×2 |  | `packages/agent-factory/src/plan/architect.ts:43-47` |
| [`Brainstorm`](plan/brainstorm.ts.md#interface-Brainstorm) | type | ×2 | ×5 |  | `packages/agent-factory/src/plan/brainstorm.ts:236-251` |
| [`GraphAgentInput`](plan/brainstorm-graph.ts.md#interface-GraphAgentInput) | type | ×2 | ×3 | An agent's run belongs to its plan (`planName`) or to the wave or task `parentId`. `lastFact`: the time of the last… | `packages/agent-factory/src/plan/brainstorm-graph.ts:38` |
| [`GraphTaskInput`](plan/brainstorm-graph.ts.md#interface-GraphTaskInput) | type | ×2 | ×2 | `span` null before the task started; `commit` once its change merged. | `packages/agent-factory/src/plan/brainstorm-graph.ts:25` |
| [`Point`](plan/plan-points.ts.md#interface-Point) | interface | ×2 | ×3 | Something a reviewer or coder noted, as a plan's list keeps it. | `packages/agent-factory/src/plan/plan-points.ts:25-41` |
| [`brainstormGraph`](plan/brainstorm-graph.ts.md#interface-brainstormGraph) | function | ×2 | ×2 |  | `packages/agent-factory/src/plan/brainstorm-graph.ts:57-195` |
| [`brainstormSession`](plan/brainstorm.ts.md#interface-brainstormSession) | function | ×2 | ×4 | The brainstorm `origin` opened, null for an ordinary session. | `packages/agent-factory/src/plan/brainstorm.ts:339-347` |
| [`isPlanLanded`](plan/plan-store.ts.md#interface-isPlanLanded) | function | ×2 | ×2 | Whether the plan landed and no wave was declared since, which would reopen it; false for a store without a plan. | `packages/agent-factory/src/plan/plan-store.ts:238-243` |
| [`markBrainstormSession`](plan/brainstorm.ts.md#interface-markBrainstormSession) | function | ×2 | ×2 | Make `origin` a factory session of the brainstorm of `repo`, with each log's last seq as its baseline; a later call… | `packages/agent-factory/src/plan/brainstorm.ts:330-336` |
| [`planNamesByStore`](plan/plan-store.ts.md#interface-planNamesByStore) | function | ×2 | ×2 | The plan name each store in the plan records' `factory_plans` belongs to: that of the first record claiming it. | `packages/agent-factory/src/plan/plan-store.ts:26-32` |
| [`planPoints`](plan/plan-points.ts.md#interface-planPoints) | function | ×2 | ×3 | The plan's list: every point of its waves but the dropped ones, oldest first. | `packages/agent-factory/src/plan/plan-points.ts:122-126` |
| [`planSpecifications`](plan/plan-store.ts.md#interface-planSpecifications) | function | ×2 | ×2 | The specifications of the plan store `plan` for its own repository, in brainstorm order; `not_found` without a plan… | `packages/agent-factory/src/plan/plan-store.ts:63-68` |
| [`readArchitectLog`](plan/architect.ts.md#interface-readArchitectLog) | function | ×2 | ×2 |  | `packages/agent-factory/src/plan/architect.ts:56-59` |
| [`startApprovedPlan`](plan/plan-approval.ts.md#interface-startApprovedPlan) | function | ×2 | ×2 | Starts the approved plan `planName` of `brainstormRepo`'s brainstorm in the current release: its plan stores, the waves… | `packages/agent-factory/src/plan/plan-approval.ts:414-417` |
| [`syncTarget`](plan/target-sync.ts.md#interface-syncTarget) | function | ×2 | ×2 | Brings every branch of `repo` forked from `target` up to date, recursively: the green target tip into open plan… | `packages/agent-factory/src/plan/target-sync.ts:39-55` |
| [`waveFeedback`](plan/feedback.ts.md#interface-waveFeedback) | function | ×2 | ×3 | The entries of the wave `wave` of the plan store `plan`, oldest first; none without a plan. | `packages/agent-factory/src/plan/feedback.ts:39-53` |
| [`waveRetryBase`](plan/plan-store.ts.md#interface-waveRetryBase) | function | ×2 | ×2 | The tip of a wave's target a `waves.retry` works from: a plan's central branch synced first, `conflict` when that sync… | `packages/agent-factory/src/plan/plan-store.ts:218-223` |
| [`ARCHITECT_DONE_TOOL`](plan/architect.ts.md#interface-ARCHITECT_DONE_TOOL) | constant | ×1 | ×3 |  | `packages/agent-factory/src/plan/architect.ts:37` |
| [`BrainstormRoleName`](plan/brainstorm.ts.md#interface-BrainstormRoleName) | type | ×1 | ×1 |  | `packages/agent-factory/src/plan/brainstorm.ts:170` |
| [`GraphPlanInput`](plan/brainstorm-graph.ts.md#interface-GraphPlanInput) | type | ×1 | ×1 |  | `packages/agent-factory/src/plan/brainstorm-graph.ts:33` |
| [`GraphWaveInput`](plan/brainstorm-graph.ts.md#interface-GraphWaveInput) | type | ×1 | ×1 | `span` null before the wave started. | `packages/agent-factory/src/plan/brainstorm-graph.ts:27` |
| [`LandingScope`](plan/plan-landing.ts.md#interface-LandingScope) | type | ×1 | ×1 | What a landing covers first: the ids of the waves no earlier landing covered, and their owner entries it appended. | `packages/agent-factory/src/plan/plan-landing.ts:48` |
| [`PLAN_FIX_WAVES`](plan/plan-landing.ts.md#interface-PLAN_FIX_WAVES) | constant | ×1 | ×1 | How many fix waves a plan's landing stops declare; past it a stop fails the landing. | `packages/agent-factory/src/plan/plan-landing.ts:105` |
| [`PlanStatus`](plan/brainstorm-graph.ts.md#interface-PlanStatus) | type | ×1 | ×1 | A plan's status from its stores: `planned` names none, `building` names some not all landed, `landed` all landed,… | `packages/agent-factory/src/plan/brainstorm-graph.ts:32` |
| [`WAVE_PLAN_STEPS`](plan/plan-store.ts.md#interface-WAVE_PLAN_STEPS) | constant | ×1 | ×2 | The plan steps of declaring and updating a plan's wave, handed to `declareWave` and `updateWave`. | `packages/agent-factory/src/plan/plan-store.ts:207-215` |
| [`affectedFiles`](plan/sync-facts.ts.md#interface-affectedFiles) | function | ×1 | ×1 | The changed files that matter to the touched ones, sorted: changed ∩ touched, plus each changed file a touched file… | `packages/agent-factory/src/plan/sync-facts.ts:81-88` |
| [`approvalPlanName`](plan/plan-approval.ts.md#interface-approvalPlanName) | function | ×1 | ×1 | The plan name a written plan or specification item belongs to; undefined for any other record or a purge. | `packages/agent-factory/src/plan/plan-approval.ts:475-478` |
| [`architectNoticePlans`](plan/plan-views.ts.md#interface-architectNoticePlans) | function | ×1 | ×1 | Those of `plans` whose architect's latest turn is of the Pi session `origin`. | `packages/agent-factory/src/plan/plan-views.ts:89-91` |
| [`brainstormOf`](plan/brainstorm.ts.md#interface-brainstormOf) | function | ×1 | ×1 |  | `packages/agent-factory/src/plan/brainstorm.ts:273-301` |
| [`changedFiles`](plan/sync-facts.ts.md#interface-changedFiles) | function | ×1 | ×1 | Files `from..to` changes, sorted. | `packages/agent-factory/src/plan/sync-facts.ts:68-70` |
| [`closePoints`](plan/plan-points.ts.md#interface-closePoints) | function | ×1 | ×1 |  | `packages/agent-factory/src/plan/plan-points.ts:257-266` |
| [`closingMinorsTask`](plan/plan-points.ts.md#interface-closingMinorsTask) | function | ×1 | ×1 | The closing minors task of `fold`, its plan's last wave about to merge (contract minors-carry): every open minor point… | `packages/agent-factory/src/plan/plan-points.ts:238-252` |
| [`createPlanStore`](plan/plan-store.ts.md#interface-createPlanStore) | function | ×1 | ×1 | The plan store `&lt;basename(repo)>/&lt;planName>` with its central branch `planName` off the branch checked out in `repo`,… | `packages/agent-factory/src/plan/plan-store.ts:132-153` |
| [`findBrainstorm`](plan/brainstorm.ts.md#interface-findBrainstorm) | function | ×1 | ×1 | The brainstorm of `repo`, or null when it has no brainstorm store. | `packages/agent-factory/src/plan/brainstorm.ts:310-312` |
| [`finishPlan`](plan/plan-landing.ts.md#interface-finishPlan) | function | ×1 | ×1 | Lands the central branch into the plan's target branch with the waves' landing (`mergeTask`): its tip proven green… | `packages/agent-factory/src/plan/plan-landing.ts:73-82` |
| [`fromParam`](plan/brainstorm.ts.md#interface-fromParam) | function | ×1 | ×1 | The checked `from` ids: each a live idea or decision of the brainstorm the caller's session has open (else the task… | `packages/agent-factory/src/plan/brainstorm.ts:378-390` |
| [`landFinishedPlan`](plan/plan-stage.ts.md#interface-landFinishedPlan) | function | ×1 | ×1 | Runs the plan's approval first, so a dependent it declares keeps the plan open; a failed approval is noted and the… | `packages/agent-factory/src/plan/plan-stage.ts:38-85` |
| [`lookBrainstorm`](plan/brainstorm.ts.md#interface-lookBrainstorm) | function | ×1 | ×1 | Every log of the brainstorm as the user sees it. | `packages/agent-factory/src/plan/brainstorm.ts:363-367` |
| [`ownerNotesPath`](plan/owner-notes.ts.md#interface-ownerNotesPath) | constant | ×1 | ×1 |  | `packages/agent-factory/src/plan/owner-notes.ts:25` |
| [`performUserCall`](plan/plan-approval.ts.md#interface-performUserCall) | function | ×1 | ×1 | `brainstorm.call`: one op of the user's schema on `record`, then the approval of a written plan or specification. | `packages/agent-factory/src/plan/plan-approval.ts:498-526` |
| [`planLook`](plan/plan-views.ts.md#interface-planLook) | function | ×1 | ×1 | `planView` and the time of the last fact its records hold of each agent's run, by handle: the architect's last ended… | `packages/agent-factory/src/plan/plan-views.ts:24-37` |
| [`recordGraph`](plan/brainstorm-graph.ts.md#interface-recordGraph) | function | ×1 | ×1 | The graph of the brainstorm records alone, without the work they reached. | `packages/agent-factory/src/plan/brainstorm-graph.ts:198-200` |
| [`recordWavePoints`](plan/plan-points.ts.md#interface-recordWavePoints) | function | ×1 | ×1 | Appends the wave's points to its plan's list, settles the points its done minors tasks were given and carries its open… | `packages/agent-factory/src/plan/plan-points.ts:218-229` |
| [`recordedTargetGate`](plan/sync-facts.ts.md#interface-recordedTargetGate) | function | ×1 | ×1 | `targetGate` from what is recorded, starting nothing; null when only a new proof can tell. | `packages/agent-factory/src/plan/sync-facts.ts:41-49` |
| [`requireBrainstorm`](plan/brainstorm.ts.md#interface-requireBrainstorm) | function | ×1 | ×1 | The brainstorm of `repo`, its writes as `origin`'s like `openBrainstorm`'s; `not_found` when it has no brainstorm store. | `packages/agent-factory/src/plan/brainstorm.ts:315-318` |
| [`requireSpecificationEditable`](plan/plan-approval.ts.md#interface-requireSpecificationEditable) | function | ×1 | ×1 | Throws `refused` when the specification `id` has a wave that takes no new goal any more (reviewing, merging, merged). | `packages/agent-factory/src/plan/plan-approval.ts:212-221` |
| [`sessionBrainstormLook`](plan/brainstorm.ts.md#interface-sessionBrainstormLook) | function | ×1 | ×1 | The brainstorm of the session's mark; null for an ordinary session or a brainstorm without store (never creates one). | `packages/agent-factory/src/plan/brainstorm.ts:370-375` |
| [`sessionPlanViews`](plan/plan-views.ts.md#interface-sessionPlanViews) | function | ×1 | ×1 | The plans whose architect had a turn of the Pi session `origin`, chosen by their logs: no other plan's sessions are… | `packages/agent-factory/src/plan/plan-views.ts:94-101` |
| [`sessionsOf`](plan/brainstorm.ts.md#interface-sessionsOf) | function | ×1 | ×2 | The sessions a record's values name; none for a record older than the field. | `packages/agent-factory/src/plan/brainstorm.ts:74-76` |
| [`specificationMarkdown`](plan/plan-store.ts.md#interface-specificationMarkdown) | function | ×1 | ×1 | What was asked of one specification as markdown, a wave's `goal`: its heading, its own id as `From`, then Today,… | `packages/agent-factory/src/plan/plan-store.ts:118-122` |
| [`storeFeedback`](plan/feedback.ts.md#interface-storeFeedback) | function | ×1 | ×1 | Adds the entry to the brainstorm of `plan`'s plan record: true when it landed, false when there is no plan to keep it. | `packages/agent-factory/src/plan/feedback.ts:29-36` |
| [`syncMessage`](plan/sync-facts.ts.md#interface-syncMessage) | function | ×1 | ×1 | The message of an affected sync: `conflicts` first (resolving them comes before one's own work), the waves merged in… | `packages/agent-factory/src/plan/sync-facts.ts:103-115` |
| [`targetGate`](plan/sync-facts.ts.md#interface-targetGate) | function | ×1 | ×1 | Whether `commit` of `target` may be synced. A commit no plan landed is proven (`baseProof`, which skips a wave's merge… | `packages/agent-factory/src/plan/sync-facts.ts:33-38` |
| [`touchedFiles`](plan/sync-facts.ts.md#interface-touchedFiles) | function | ×1 | ×1 | Files changed since `base` in `root`: committed plus uncommitted (tracked and untracked), sorted. | `packages/agent-factory/src/plan/sync-facts.ts:73-75` |
| [`wavePlanDocument`](plan/plan-stage.ts.md#interface-wavePlanDocument) | function | ×1 | ×1 | The wave's plan as one document (`plans.get`'s full card text); null for a store without a plan record. | `packages/agent-factory/src/plan/plan-stage.ts:88-96` |
| [`wavesOfPlan`](plan/plan-store.ts.md#interface-wavesOfPlan) | function | ×1 | ×1 | The waves of the plan, oldest first. | `packages/agent-factory/src/plan/plan-store.ts:226-228` |

**`readPlanState`** · `packages/agent-factory/src/plan/plan-state.ts:60-64` · function · ×6 files · ×6 uses

```ts
export async function readPlanState(store: string): Promise<PlanState | null>
```

The kept fold of `store`; null when the store is no plan.

**`openBrainstorm`** · `packages/agent-factory/src/plan/brainstorm.ts:304-307` · function · ×3 files · ×5 uses

```ts
export async function openBrainstorm(repo: string, origin?: string): Promise<Brainstorm>
```

The brainstorm of `repo` (its primary checkout), its store created when missing; with `origin`, each add is stamped as that session's.

**`planView`** · `packages/agent-factory/src/plan/plan-views.ts:16-18` · function · ×3 files · ×3 uses

```ts
export async function planView(store: string): Promise<PlanView | null>
```

The plan's agents of `store`, null when it has neither an architect turn nor a scout.

**`ARCHITECT_PLAN_ENV`** · `packages/agent-factory/src/plan/architect.ts:36` · constant · ×2 files · ×3 uses

```ts
export const ARCHITECT_PLAN_ENV
```

**`ArchitectEvent`** · `packages/agent-factory/src/plan/architect.ts:43-47` · type · ×2 files · ×2 uses

```ts
export type ArchitectEvent
```

**`Brainstorm`** · `packages/agent-factory/src/plan/brainstorm.ts:236-251` · type · ×2 files · ×5 uses

```ts
export type Brainstorm
```

**`GraphAgentInput`** · `packages/agent-factory/src/plan/brainstorm-graph.ts:38` · type · ×2 files · ×3 uses

```ts
export type GraphAgentInput
```

An agent's run belongs to its plan (`planName`) or to the wave or task `parentId`. `lastFact`: the time of the last
fact its records hold of its run, null when they hold none.

**`GraphTaskInput`** · `packages/agent-factory/src/plan/brainstorm-graph.ts:25` · type · ×2 files · ×2 uses

```ts
export type GraphTaskInput
```

`span` null before the task started; `commit` once its change merged.

**`Point`** · `packages/agent-factory/src/plan/plan-points.ts:25-41` · interface · ×2 files · ×3 uses

```ts
export interface Point
```

Something a reviewer or coder noted, as a plan's list keeps it.

**`brainstormGraph`** · `packages/agent-factory/src/plan/brainstorm-graph.ts:57-195` · function · ×2 files · ×2 uses

```ts
export function brainstormGraph(input: BrainstormGraphInput): BrainstormGraph
```

**`brainstormSession`** · `packages/agent-factory/src/plan/brainstorm.ts:339-347` · function · ×2 files · ×4 uses

```ts
export function brainstormSession(origin: string): BrainstormMark | null
```

The brainstorm `origin` opened, null for an ordinary session.

**`isPlanLanded`** · `packages/agent-factory/src/plan/plan-store.ts:238-243` · function · ×2 files · ×2 uses

```ts
export async function isPlanLanded(store: string): Promise<boolean>
```

Whether the plan landed and no wave was declared since, which would reopen it; false for a store without a plan.

**`markBrainstormSession`** · `packages/agent-factory/src/plan/brainstorm.ts:330-336` · function · ×2 files · ×2 uses

```ts
export async function markBrainstormSession(origin: string, repo: string): Promise<BrainstormMark & { seqs: Record<BrainstormRecordName, number> }>
```

Make `origin` a factory session of the brainstorm of `repo`, with each log's last seq as its baseline; a later call overwrites: a session works with the brainstorm it opened last.

**`planNamesByStore`** · `packages/agent-factory/src/plan/plan-store.ts:26-32` · function · ×2 files · ×2 uses

```ts
export function planNamesByStore(planRecords: readonly Item[]): Map<string, string>
```

The plan name each store in the plan records' `factory_plans` belongs to: that of the first record claiming it.

**`planPoints`** · `packages/agent-factory/src/plan/plan-points.ts:122-126` · function · ×2 files · ×3 uses

```ts
export async function planPoints(store: string): Promise<Point[]>
```

The plan's list: every point of its waves but the dropped ones, oldest first.

**`planSpecifications`** · `packages/agent-factory/src/plan/plan-store.ts:63-68` · function · ×2 files · ×2 uses

```ts
export async function planSpecifications(plan: string): Promise<PlanSpecification[]>
```

The specifications of the plan store `plan` for its own repository, in brainstorm order; `not_found` without a plan record.

**`readArchitectLog`** · `packages/agent-factory/src/plan/architect.ts:56-59` · function · ×2 files · ×2 uses

```ts
export async function readArchitectLog(store: string): Promise<ArchitectEvent[]>
```

**`startApprovedPlan`** · `packages/agent-factory/src/plan/plan-approval.ts:414-417` · function · ×2 files · ×2 uses

```ts
export async function startApprovedPlan(brainstormRepo: string, planName: string, context: { origin?: string; env?: RunnerEnv }): Promise<PlanStart>
```

Starts the approved plan `planName` of `brainstormRepo`'s brainstorm in the current release: its plan stores, the
waves its specifications may have now, and their changed goals on the waves they have. Idempotent.

**`syncTarget`** · `packages/agent-factory/src/plan/target-sync.ts:39-55` · function · ×2 files · ×2 uses

```ts
export async function syncTarget(repo: string, target: string, fallbackOrigin: string | null, env: RunnerEnv): Promise<void>
```

Brings every branch of `repo` forked from `target` up to date, recursively: the green target tip into open plan
centrals on it; each central's (or the target's) tip into its orchestrating/building waves (review not begun);
records a WaveSync for each new wave branch tip. Non-blocking per (repo, target): a held lock skips.

**`waveFeedback`** · `packages/agent-factory/src/plan/feedback.ts:39-53` · function · ×2 files · ×3 uses

```ts
export async function waveFeedback(plan: string | null, wave: string): Promise<FeedbackEntry[]>
```

The entries of the wave `wave` of the plan store `plan`, oldest first; none without a plan.

**`waveRetryBase`** · `packages/agent-factory/src/plan/plan-store.ts:218-223` · function · ×2 files · ×2 uses

```ts
export async function waveRetryBase(declaration: WaveDeclaration): Promise<{ commit: string; conflict: string | null }>
```

The tip of a wave's target a `waves.retry` works from: a plan's central branch synced first, `conflict` when that sync conflicts.

**`ARCHITECT_DONE_TOOL`** · `packages/agent-factory/src/plan/architect.ts:37` · constant · ×1 files · ×3 uses

```ts
export const ARCHITECT_DONE_TOOL
```

**`BrainstormRoleName`** · `packages/agent-factory/src/plan/brainstorm.ts:170` · type · ×1 files · ×1 uses

```ts
export type BrainstormRoleName
```

**`GraphPlanInput`** · `packages/agent-factory/src/plan/brainstorm-graph.ts:33` · type · ×1 files · ×1 uses

```ts
export type GraphPlanInput
```

**`GraphWaveInput`** · `packages/agent-factory/src/plan/brainstorm-graph.ts:27` · type · ×1 files · ×1 uses

```ts
export type GraphWaveInput
```

`span` null before the wave started.

**`LandingScope`** · `packages/agent-factory/src/plan/plan-landing.ts:48` · type · ×1 files · ×1 uses

```ts
export type LandingScope
```

What a landing covers first: the ids of the waves no earlier landing covered, and their owner entries it appended.

**`PLAN_FIX_WAVES`** · `packages/agent-factory/src/plan/plan-landing.ts:105` · constant · ×1 files · ×1 uses

```ts
export const PLAN_FIX_WAVES
```

How many fix waves a plan's landing stops declare; past it a stop fails the landing.

**`PlanStatus`** · `packages/agent-factory/src/plan/brainstorm-graph.ts:32` · type · ×1 files · ×1 uses

```ts
export type PlanStatus
```

A plan's status from its stores: `planned` names none, `building` names some not all landed, `landed` all landed,
`cancelled` every store has waves, all cancelled, and none landed.

**`WAVE_PLAN_STEPS`** · `packages/agent-factory/src/plan/plan-store.ts:207-215` · constant · ×1 files · ×2 uses

```ts
export const WAVE_PLAN_STEPS: WavePlanSteps
```

The plan steps of declaring and updating a plan's wave, handed to `declareWave` and `updateWave`.

**`affectedFiles`** · `packages/agent-factory/src/plan/sync-facts.ts:81-88` · function · ×1 files · ×1 uses

```ts
export async function affectedFiles(repo: string, commit: string | null, changed: readonly string[], touched: readonly string[]): Promise<string[]>
```

The changed files that matter to the touched ones, sorted: changed ∩ touched, plus each changed file a touched file
imports (repo-map's imports, read at `commit` of `repo`, null = its working tree). Empty = unaffected.

**`approvalPlanName`** · `packages/agent-factory/src/plan/plan-approval.ts:475-478` · function · ×1 files · ×1 uses

```ts
export function approvalPlanName(record: string, item: Item | null): string | undefined
```

The plan name a written plan or specification item belongs to; undefined for any other record or a purge.

**`architectNoticePlans`** · `packages/agent-factory/src/plan/plan-views.ts:89-91` · function · ×1 files · ×1 uses

```ts
export function architectNoticePlans(plans: readonly PlanView[], origin: string): PlanView[]
```

Those of `plans` whose architect's latest turn is of the Pi session `origin`.

**`brainstormOf`** · `packages/agent-factory/src/plan/brainstorm.ts:273-301` · function · ×1 files · ×1 uses

```ts
export function brainstormOf(repo: string, origin: string | null): Brainstorm
```

**`changedFiles`** · `packages/agent-factory/src/plan/sync-facts.ts:68-70` · function · ×1 files · ×1 uses

```ts
export async function changedFiles(cwd: string, from: string, to: string): Promise<string[]>
```

Files `from..to` changes, sorted.

**`closePoints`** · `packages/agent-factory/src/plan/plan-points.ts:257-266` · function · ×1 files · ×1 uses

```ts
export async function closePoints(store: string, pointIds: readonly string[], dropped: boolean): Promise<ClosedPoints>
```

**`closingMinorsTask`** · `packages/agent-factory/src/plan/plan-points.ts:238-252` · function · ×1 files · ×1 uses

```ts
export async function closingMinorsTask(fold: WaveFold, pending: readonly NewWaveEvent[]): Promise<{ key: string; events: NewWaveEvent[] } | null>
```

The closing minors task of `fold`, its plan's last wave about to merge (contract minors-carry): every open minor
point of the store without a why and the wave's own minor findings so far, but those given to a done minors task of
the wave. Null without a plan record, with `fixMinors` off, while another wave of the store is not final, or with no
point left. `pending`: the events the stage choice will append, not yet in the log; the minor findings of a `review`
among them count as the wave's own. The caller checks that the wave has no closing task yet (`hasClosingMinorsTask`).

**`createPlanStore`** · `packages/agent-factory/src/plan/plan-store.ts:132-153` · function · ×1 files · ×1 uses

```ts
export async function createPlanStore(repo: string, planName: string, brainstormRepo: string, origin: string | undefined): Promise<PlanState>
```

The plan store `<basename(repo)>/<planName>` with its central branch `planName` off the branch checked out in `repo`, its worktree and plan log.

**`findBrainstorm`** · `packages/agent-factory/src/plan/brainstorm.ts:310-312` · function · ×1 files · ×1 uses

```ts
export function findBrainstorm(repo: string): Brainstorm | null
```

The brainstorm of `repo`, or null when it has no brainstorm store.

**`finishPlan`** · `packages/agent-factory/src/plan/plan-landing.ts:73-82` · function · ×1 files · ×1 uses

```ts
export async function finishPlan(plan: string, caller: LandingCaller): Promise<PlanLanding>
```

Lands the central branch into the plan's target branch with the waves' landing (`mergeTask`): its tip proven green
first (`baseProof`). A central branch holding the target fast-forwards it; one behind gets the target merged in, which
the merge gates then run on. Then removes the waves' review worktrees.

**`fromParam`** · `packages/agent-factory/src/plan/brainstorm.ts:378-390` · function · ×1 files · ×1 uses

```ts
export async function fromParam(repo: string, value: string[] | undefined, origin: string | null): Promise<string[] | undefined>
```

The checked `from` ids: each a live idea or decision of the brainstorm the caller's session has open (else the task repo's); undefined when absent or empty.

**`landFinishedPlan`** · `packages/agent-factory/src/plan/plan-stage.ts:38-85` · function · ×1 files · ×1 uses

```ts
export async function landFinishedPlan(fold: WaveFold, callTool: FactoryToolCall): Promise<boolean>
```

Runs the plan's approval first, so a dependent it declares keeps the plan open; a failed approval is noted and the
landing is still decided. The plan lands once every wave of each of its stores is final, one merged, and every
specification of the plan, in every repository, has a merged wave.
Landing: `plans.finish` lands each store not landed yet, in builds-on order, which notes its landing and runs the
approval again. A failure stops the sequence and reaches the supervisor as a note. A landing that waits for its
proof or declared the store's fix wave pauses it without a note: the proof's runner or the fix wave's final stage
pokes the plan stage again, which goes on from that store.
Once every store has landed, the plan's dependency checkouts are removed.
Answers whether a store's landing waits on uncommitted files of its target's checkout: nothing pokes it, the caller
tries again.

**`lookBrainstorm`** · `packages/agent-factory/src/plan/brainstorm.ts:363-367` · function · ×1 files · ×1 uses

```ts
export async function lookBrainstorm(brainstorm: Brainstorm): Promise<BrainstormLook>
```

Every log of the brainstorm as the user sees it.

**`ownerNotesPath`** · `packages/agent-factory/src/plan/owner-notes.ts:25` · constant · ×1 files · ×1 uses

```ts
export const ownerNotesPath
```

**`performUserCall`** · `packages/agent-factory/src/plan/plan-approval.ts:498-526` · function · ×1 files · ×1 uses

```ts
export async function performUserCall(
  brainstorm: Brainstorm,
  record: BrainstormRecordName,
  call: UserBrainstormCall,
  context: { origin: string; env?: RunnerEnv },
): Promise<{ item: Item | null; started: Awaited<ReturnType<typeof startApprovedPlan>> | null }>
```

`brainstorm.call`: one op of the user's schema on `record`, then the approval of a written plan or specification.
- `brainstorm` writes as the calling session `context.origin`: an add belongs to it, an edit adopts a record without owner
- An edit or purge of a record of another brainstorm session is refused before the write, except parking, unparking or
  purging an idea (`isIdeaHousekeeping`): the owner clears ideas from any session, and the idea keeps its session
- An edit of a specification whose wave takes no new goal is refused before the write
- A plan that fails to start after the write keeps the item written; the error says so

**`planLook`** · `packages/agent-factory/src/plan/plan-views.ts:24-37` · function · ×1 files · ×1 uses

```ts
export async function planLook(store: string): Promise<{ view: PlanView; lastFacts: Map<string, string> } | null>
```

`planView` and the time of the last fact its records hold of each agent's run, by handle: the architect's last ended
turn, each scout's end; an agent without one is absent.

**`recordGraph`** · `packages/agent-factory/src/plan/brainstorm-graph.ts:198-200` · function · ×1 files · ×1 uses

```ts
export function recordGraph(logs: BrainstormLook["logs"]): BrainstormGraph
```

The graph of the brainstorm records alone, without the work they reached.

**`recordWavePoints`** · `packages/agent-factory/src/plan/plan-points.ts:218-229` · function · ×1 files · ×1 uses

```ts
export async function recordWavePoints(view: WaveView, events: readonly WaveEvent[]): Promise<PointsSummary>
```

Appends the wave's points to its plan's list, settles the points its done minors tasks were given and carries its
open minor points on; answers the counts after settling. For a wave with a plan only.

**`recordedTargetGate`** · `packages/agent-factory/src/plan/sync-facts.ts:41-49` · function · ×1 files · ×1 uses

```ts
export async function recordedTargetGate(repo: string, commit: string): Promise<TargetGate | null>
```

`targetGate` from what is recorded, starting nothing; null when only a new proof can tell.

**`requireBrainstorm`** · `packages/agent-factory/src/plan/brainstorm.ts:315-318` · function · ×1 files · ×1 uses

```ts
export function requireBrainstorm(repo: string, origin?: string): Brainstorm
```

The brainstorm of `repo`, its writes as `origin`'s like `openBrainstorm`'s; `not_found` when it has no brainstorm store.

**`requireSpecificationEditable`** · `packages/agent-factory/src/plan/plan-approval.ts:212-221` · function · ×1 files · ×1 uses

```ts
export async function requireSpecificationEditable(brainstorm: Brainstorm, id: string): Promise<void>
```

Throws `refused` when the specification `id` has a wave that takes no new goal any more (reviewing, merging, merged).

**`sessionBrainstormLook`** · `packages/agent-factory/src/plan/brainstorm.ts:370-375` · function · ×1 files · ×1 uses

```ts
export async function sessionBrainstormLook(origin: string): Promise<BrainstormLook | null>
```

The brainstorm of the session's mark; null for an ordinary session or a brainstorm without store (never creates one).

**`sessionPlanViews`** · `packages/agent-factory/src/plan/plan-views.ts:94-101` · function · ×1 files · ×1 uses

```ts
export async function sessionPlanViews(origin: string): Promise<PlanView[]>
```

The plans whose architect had a turn of the Pi session `origin`, chosen by their logs: no other plan's sessions are read.

**`sessionsOf`** · `packages/agent-factory/src/plan/brainstorm.ts:74-76` · function · ×1 files · ×2 uses

```ts
export function sessionsOf(values: Record<string, unknown> | undefined): string[]
```

The sessions a record's values name; none for a record older than the field.

**`specificationMarkdown`** · `packages/agent-factory/src/plan/plan-store.ts:118-122` · function · ×1 files · ×1 uses

```ts
export function specificationMarkdown(specification: PlanSpecification): string
```

What was asked of one specification as markdown, a wave's `goal`: its heading, its own id as `From`, then Today,
Requirements and Constraints as bullets, each only with entries.
- The approval compares an open wave's goal with this render: any change of it changes every open wave's goal

**`storeFeedback`** · `packages/agent-factory/src/plan/feedback.ts:29-36` · function · ×1 files · ×1 uses

```ts
export async function storeFeedback(plan: string | null, entry: FeedbackEntry): Promise<boolean>
```

Adds the entry to the brainstorm of `plan`'s plan record: true when it landed, false when there is no plan to keep it.

**`syncMessage`** · `packages/agent-factory/src/plan/sync-facts.ts:103-115` · function · ×1 files · ×1 uses

```ts
export async function syncMessage({ cwd, from, to, files, conflicts }: SyncMessageInput): Promise<string>
```

The message of an affected sync: `conflicts` first (resolving them comes before one's own work), the waves merged
in `from..to` with the specifications they served, the subjects of the commits touching `files`, then each file's
diff, cut at `SYNC_DIFF_LINES` in total; a file cut or left out is named with the `git diff` that shows it.

**`targetGate`** · `packages/agent-factory/src/plan/sync-facts.ts:33-38` · function · ×1 files · ×1 uses

```ts
export async function targetGate(repo: string, target: string, commit: string, fallbackOrigin: string | null, env: RunnerEnv): Promise<TargetGate>
```

Whether `commit` of `target` may be synced. A commit no plan landed is proven (`baseProof`, which skips a wave's merge commit; a
passed, flaky or running proof reused) with `fallbackOrigin` told of its end: every commit the factory authored is
green already, so the author of an unproven commit is outside it.

**`touchedFiles`** · `packages/agent-factory/src/plan/sync-facts.ts:73-75` · function · ×1 files · ×1 uses

```ts
export async function touchedFiles(root: string, base: string): Promise<string[]>
```

Files changed since `base` in `root`: committed plus uncommitted (tracked and untracked), sorted.

**`wavePlanDocument`** · `packages/agent-factory/src/plan/plan-stage.ts:88-96` · function · ×1 files · ×1 uses

```ts
export async function wavePlanDocument(fold: WaveFold, callTool: FactoryToolCall): Promise<string | null>
```

The wave's plan as one document (`plans.get`'s full card text); null for a store without a plan record.

**`wavesOfPlan`** · `packages/agent-factory/src/plan/plan-store.ts:226-228` · function · ×1 files · ×1 uses

```ts
export async function wavesOfPlan(plan: PlanState): Promise<WaveFile[]>
```

The waves of the plan, oldest first.
