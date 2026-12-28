# `packages/agent-factory/src/plan`

Carries a plan from its brainstorm through approval and building to landing on the repository's target branch.

A plan groups specifications that are built as waves (batches of tasks built and merged together), in parallel unless one is linked to another, of its own or another plan, and land once all are merged, one repository after another when there are several; a `plans.finish` called by hand checks its own repository alone. Per repository it has a store and a central branch, so unfinished work stays off the target branch until the plan's waves are finished and checked. The brainstorm, the repository's shared planning records, is where the user and the supervising agent decide what to build and which specifications wait for others.

`plan-standing.ts` judges from the records, and before a start also from the repositories' branches, whether an approved plan may start, runs, waits for waves of others, landed, was cancelled or is stuck; `plan-approval.ts` then creates the plan's stores and declares a wave for each specification, queued when it is linked to another; one linked into another repository gets its wave once that one merged, after an architect agent has written the contracts between them if the plan asks for one. When a wave ends, `plan-stage.ts` repeats the approval, which is safe to run again, and once every wave is final and every specification has a merged one, `plan-landing.ts` merges each repository's central branch into its target, unless a goal links to a wave of another plan which that target does not hold yet: then nothing is recorded and the plan lands later; a failing check there becomes a fix wave where possible and otherwise fails the landing. `plan-due.ts` starts approved plans that have not started, and wakes queued waves that became free, after a landing, after a wave's end, after a change of links (`link-changes.ts`, which every write of the brainstorm by the user or a supervisor and every batch of `graph-apply.ts` passes) and on the backend's regular sweep; except in a sandbox, the same run resumes what a dead process left: it wakes a finished plan whose landing stopped without failing or was held back by such a link, and starts a cut-off architect again a limited number of times. When a target moved, the shared sync of `central-worktree/` brings its checked tip into the plans' branches in a background run; a conflict, met there or at the landing, leaves the plan's branch as it is and `plan-fix-waves.ts` declares a fix wave for it, once per commit of the target, while the plan's other waves go on; `sync-facts.ts` tells that sync which plans are open, found through waves open or written to within the last day, and which commits a plan landed. `graph.ts` joins goals with their current waves: it reads the open plans as a graph of goals and links for the action `graph.get`, and also reads any single goal, a landed plan's included, or the goals and waves around one wave, with their contracts. `graph-apply.ts` changes that graph for `graph.apply`: it writes a batch of links and moves of goals that have not started whole or not at all, removes the waiting waves of the moved goals and starts the approved plans that got them. Apart from this flow, `planner.ts` runs an optional agent on request, one per repository at a time in a background process (`planner-runner.ts`), that reduces the links between open plans through `graph-apply.ts`; no approval, wave or landing waits for it, and once it ended, the runner has the supervisors of the plans it changed told. `message-kinds.ts` says at each call who is in the message pools through which supervisors, orchestrators and the planner write to each other, `coder-kind.ts` who is in those of each coder and its orchestrator or supervisor; `plan-supervisors.ts` holds what both share: who supervises a plan, wave or task, which plans are live, and as whom a session sits in a pool. State lives in each plan store's event log, in the brainstorm's record logs and, for the architect's turns and the planner's runs, in a log per plan store or repository in the factory home.

## Boundaries

- May import base, central-worktree, pool, agents, task, wave-graph and wave; code of the tiers above (stats, views, actions, pi) is passed in by the callers of the architect, planner, landing and wave-end steps
- The architect, planner, landing and wave-end files must not import pi or actions themselves; the architect's background runner is where the pi check is handed in
- `wave/` may import only the brainstorm's and the plan state's records from here

## Where to change

- Change what refuses a plan's start, or when a plan counts as waiting, stuck or landed: `packages/agent-factory/src/plan/plan-standing.ts`, `packages/agent-factory/src/plan/plan-startable.ts`, `packages/agent-factory/src/plan/plan-store.ts`
- Change when a specification's wave is declared, or the goal text it gets: `packages/agent-factory/src/plan/plan-approval.ts`, `packages/agent-factory/src/plan/plan-store.ts`
- Change who may change links or move goals, and when such a batch is refused: `packages/agent-factory/src/plan/graph-apply.ts`
- Add or change a field of ideas, questions, decisions, plans or specifications: `packages/agent-factory/src/plan/brainstorm.ts`
- Change which plans follow their target, or which commits count as a plan's landing: `packages/agent-factory/src/plan/sync-facts.ts`
- Change what happens to medium review findings after a wave merges: `packages/agent-factory/src/plan/plan-points.ts`

## Parent

- [`packages/agent-factory/src/`](../src.md)

## Contents

| Name                                                       | Description |
| ---------------------------------------------------------- | --- |
| [`architect-runner.ts`](plan/architect-runner.ts.md)       | Background process that runs one architect turn for a plan, then lets the plan's waiting waves start. |
| [`architect.ts`](plan/architect.ts.md)                     | Runs a plan's architect, the read-only agent that links its goals and writes contracts between them, and logs its turns. |
| [`architecture-result.ts`](plan/architecture-result.ts.md) | Checks what a plan's architect hands over: its decisions and that every contract it names exists. |
| [`brainstorm-graph.ts`](plan/brainstorm-graph.ts.md)       | Computes how ideas, questions, decisions, plans, waves, tasks and agents relate, with status and cost per item. |
| [`brainstorm.ts`](plan/brainstorm.ts.md)                   | Stores a repository's brainstorm: its ideas, questions, decisions, plans, specifications and points. |
| [`coder-kind.ts`](plan/coder-kind.ts.md)                   | Who is in the message pools of the coders (contract coder-pools): a task's coder, a documenter included, and its… |
| [`feedback.ts`](plan/feedback.ts.md)                       | Defines the old `feedback` tool of factory agents and the shape in which a piece of feedback becomes a finding. |
| [`graph-apply.ts`](plan/graph-apply.ts.md)                 | Changes the graph of the open plans in one batch, completely or not at all (contracts graph-action, graph-batch): links… |
| [`graph.ts`](plan/graph.ts.md)                             | Reads the goals of a brainstorm, each joined with its current wave. Reads only. |
| [`link-changes.ts`](plan/link-changes.ts.md)               | What follows a change of links between goals, or of the plan a goal belongs to (contract wave-links): the factory acts… |
| [`message-kinds.ts`](plan/message-kinds.ts.md)             | Who is in the factory's message pools `repository`, `plan` and `orchestrator` (contracts factory-pools, pool-inboxes… |
| [`owner-notes.ts`](plan/owner-notes.ts.md)                 | Writes a plan's owner notes: what the person who asked for the change can now do, should know and must decide. |
| [`plan-approval.ts`](plan/plan-approval.ts.md)             | Turns an approved plan into work: its stores, a wave per specification and changed goals. |
| [`plan-due.ts`](plan/plan-due.ts.md)                       | Starts every approved plan that has not started, resumes what a dead process left and wakes waves that may go on. |
| [`plan-fix-waves.ts`](plan/plan-fix-waves.ts.md)           | The fix waves `&lt;plan name>/fix-&lt;n>` of a plan, and the one that resolves a conflict of its central branch with its… |
| [`plan-landing.ts`](plan/plan-landing.ts.md)               | Lands a finished plan: merges its branch into the target once its checks pass, or starts a wave to fix what stops it. |
| [`plan-links.ts`](plan/plan-links.ts.md)                   | Turns links between plans, written before links named goals, into links between the plans' goals. |
| [`plan-points.ts`](plan/plan-points.ts.md)                 | Keeps a plan's list of open review remarks and hands the minor findings to tasks that fix them. |
| [`plan-stage.ts`](plan/plan-stage.ts.md)                   | What happens to a plan when one of its waves ends: start what became possible, or land the finished plan. |
| [`plan-standing.ts`](plan/plan-standing.ts.md)             | Decides where each plan stands: draft, parked, waiting, ready, running, landed, cancelled or stuck, and why |
| [`plan-startable.ts`](plan/plan-startable.ts.md)           | Checks whether an approved plan may start, and says why not before anything is created for it |
| [`plan-state.ts`](plan/plan-state.ts.md)                   | Records what happened to a plan (declared, landed, failed to land) and answers its current state. |
| [`plan-store.ts`](plan/plan-store.ts.md)                   | Creates and reads a plan's store, branch and specifications, and brings the target into the plan's branch on demand. |
| [`plan-supervisors.ts`](plan/plan-supervisors.ts.md)       | Which session supervises a plan, a wave or a private message pool, which plans are live, and what a session is for the… |
| [`plan-views.ts`](plan/plan-views.ts.md)                   | Describes a plan's own agents, its architect and scouts, for display: status, turns, time and cost. |
| [`planner-runner.ts`](plan/planner-runner.ts.md)           | `bun planner-runner.ts &lt;primary checkout>`: the planner's detached runner, the main of its job (`plannerJob`,… |
| [`planner.ts`](plan/planner.ts.md)                         | Runs a repository's planner, the read-only agent that reduces the links between open plans, and records its runs. |
| [`report-finding.ts`](plan/report-finding.ts.md)           | Stores what factory agents report through the `report_finding` tool, stamped with their task, wave, plan and commit. |
| [`run-kinds.ts`](plan/run-kinds.ts.md)                     | Who is in the message pools of agents that live for one run: `wave/&lt;wave>`, where the reviewers, coders and the… |
| [`sync-facts.ts`](plan/sync-facts.ts.md)                   | Tells branch and worktree syncs what only plan and wave records know: open plan branches, landings, conflict tasks. |
| [`work-graph.ts`](plan/work-graph.ts.md)                   | Builds the graph of a brainstorm's plans, waves and tasks: the state of each, what it waits for and its progress |

## Entry points

- [`packages/agent-factory/src/plan/architect-runner.ts`](plan/architect-runner.ts.md) — Architect job: `bun architect-runner.ts <store> <origin or "">`, spawned detached by the plan's approval

## Imports from

- [`packages/agent-factory/src/`](../src.md)
- [`packages/agent-factory/src/actions/`](actions.md)
- [`packages/agent-factory/src/agents/`](agents.md)
- [`packages/agent-factory/src/base/`](base.md)
- [`packages/agent-factory/src/central-worktree/`](central-worktree.md)
- [`packages/agent-factory/src/notify/`](notify.md)
- [`packages/agent-factory/src/task/`](task.md)
- [`packages/agent-factory/src/views/`](views.md)
- [`packages/agent-factory/src/wave/`](wave.md)
- [`packages/agent-factory/src/wave-graph/`](wave-graph.md)

## Imported by

- [`factory/`](../../../factory.md)
- [`packages/agent-factory/scripts/`](../scripts.md)
- [`packages/agent-factory/src/actions/`](actions.md)
- [`packages/agent-factory/src/agents/`](agents.md)
- [`packages/agent-factory/src/central-worktree/`](central-worktree.md)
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
| [`readPlanState`](plan/plan-state.ts.md#interface-readPlanState) | function | ×9 | ×11 | The kept fold of `store`; null when the store is no plan. | `packages/agent-factory/src/plan/plan-state.ts:65-69` |
| [`requireBrainstorm`](plan/brainstorm.ts.md#interface-requireBrainstorm) | function | ×8 | ×10 | The brainstorm of `repo`; `not_found` when it has no brainstorm store. | `packages/agent-factory/src/plan/brainstorm.ts:494-497` |
| [`findBrainstorm`](plan/brainstorm.ts.md#interface-findBrainstorm) | function | ×7 | ×8 | The brainstorm of `repo`, or null when it has no brainstorm store. | `packages/agent-factory/src/plan/brainstorm.ts:489-491` |
| [`Brainstorm`](plan/brainstorm.ts.md#interface-Brainstorm) | type | ×6 | ×11 |  | `packages/agent-factory/src/plan/brainstorm.ts:378-393` |
| [`brainstormSession`](plan/brainstorm.ts.md#interface-brainstormSession) | function | ×6 | ×8 | The brainstorm `origin` opened, null for an ordinary session. | `packages/agent-factory/src/plan/brainstorm.ts:520-528` |
| [`openBrainstorm`](plan/brainstorm.ts.md#interface-openBrainstorm) | function | ×6 | ×7 | The brainstorm of `repo` (its primary checkout), its store created when missing; with `origin`, each add is stamped as… | `packages/agent-factory/src/plan/brainstorm.ts:481-486` |
| [`syncRecords`](plan/sync-facts.ts.md#interface-syncRecords) | constant | ×4 | ×4 |  | `packages/agent-factory/src/plan/sync-facts.ts:24` |
| [`MESSAGE_KINDS`](plan/message-kinds.ts.md#interface-MESSAGE_KINDS) | constant | ×3 | ×3 | Every kind of pool of the factory, in the order an agent's pools are listed. | `packages/agent-factory/src/plan/message-kinds.ts:304` |
| [`planView`](plan/plan-views.ts.md#interface-planView) | function | ×3 | ×3 | The plan's agents of `store`, null when it has neither an architect turn nor a scout. | `packages/agent-factory/src/plan/plan-views.ts:16-18` |
| [`specificationMarkdown`](plan/plan-store.ts.md#interface-specificationMarkdown) | function | ×3 | ×3 | What was asked of one specification as markdown, a wave's `goal`: its heading, its own id as `From`, then Today,… | `packages/agent-factory/src/plan/plan-store.ts:117-121` |
| [`supervisorOf`](plan/plan-supervisors.ts.md#interface-supervisorOf) | constant | ×3 | ×3 | The session that supervises the plan: the one the factory starts it as. | `packages/agent-factory/src/plan/plan-supervisors.ts:104` |
| [`ArchitectEvent`](plan/architect.ts.md#interface-ArchitectEvent) | type | ×2 | ×2 |  | `packages/agent-factory/src/plan/architect.ts:43-47` |
| [`GraphAgentInput`](plan/brainstorm-graph.ts.md#interface-GraphAgentInput) | type | ×2 | ×3 | An agent's run belongs to its plan (`planName`) or to the wave or task `parentId`. `lastFact`: the time of the last… | `packages/agent-factory/src/plan/brainstorm-graph.ts:38` |
| [`GraphTaskInput`](plan/brainstorm-graph.ts.md#interface-GraphTaskInput) | type | ×2 | ×3 | `span` null before the task started; `commit` once its change merged. | `packages/agent-factory/src/plan/brainstorm-graph.ts:25` |
| [`PlanStanding`](plan/plan-standing.ts.md#interface-PlanStanding) | type | ×2 | ×2 | `why`: what a `stuck` plan needs or a `waiting` one waits for, else null. `after`: the live plans its goals link to.… | `packages/agent-factory/src/plan/plan-standing.ts:53` |
| [`Point`](plan/plan-points.ts.md#interface-Point) | interface | ×2 | ×4 | Something a reviewer or coder noted, as a plan's list keeps it. | `packages/agent-factory/src/plan/plan-points.ts:33-49` |
| [`WAVE_RETRY_STEPS`](plan/plan-store.ts.md#interface-WAVE_RETRY_STEPS) | constant | ×2 | ×3 | The plan steps of retrying a wave, handed to `retryWave` and `retryOnGreenTarget`. | `packages/agent-factory/src/plan/plan-store.ts:261` |
| [`appendPlanEvent`](plan/plan-state.ts.md#interface-appendPlanEvent) | function | ×2 | ×2 | Appends one event under the log's lock; the Log steps its kept fold with it. `event` may be a function of the current… | `packages/agent-factory/src/plan/plan-state.ts:75-87` |
| [`brainstormGraph`](plan/brainstorm-graph.ts.md#interface-brainstormGraph) | function | ×2 | ×2 |  | `packages/agent-factory/src/plan/brainstorm-graph.ts:60-199` |
| [`landedCommits`](plan/sync-facts.ts.md#interface-landedCommits) | constant | ×2 | ×2 |  | `packages/agent-factory/src/plan/sync-facts.ts:22` |
| [`livePlans`](plan/plan-supervisors.ts.md#interface-livePlans) | function | ×2 | ×2 | Those of `plans`, records of `brainstorm`, that are neither landed nor cancelled, in the given order. | `packages/agent-factory/src/plan/plan-supervisors.ts:113-126` |
| [`lookBrainstorm`](plan/brainstorm.ts.md#interface-lookBrainstorm) | function | ×2 | ×3 | Every log of the brainstorm as the user sees it. | `packages/agent-factory/src/plan/brainstorm.ts:553-557` |
| [`markBrainstormSession`](plan/brainstorm.ts.md#interface-markBrainstormSession) | function | ×2 | ×2 | Make `origin` a factory session of the brainstorm of `repo`, with each log's last seq as its baseline; a later call… | `packages/agent-factory/src/plan/brainstorm.ts:511-517` |
| [`planNamesByStore`](plan/plan-store.ts.md#interface-planNamesByStore) | function | ×2 | ×2 | The plan name each store in the plan records' `factory_plans` belongs to: that of the first record claiming it. | `packages/agent-factory/src/plan/plan-store.ts:32-38` |
| [`planPoints`](plan/plan-points.ts.md#interface-planPoints) | function | ×2 | ×2 | The plan's list: every point of its waves but the dropped ones, oldest first. | `packages/agent-factory/src/plan/plan-points.ts:135-139` |
| [`planRecordOf`](plan/plan-store.ts.md#interface-planRecordOf) | function | ×2 | ×2 | The plan record of `plan` in the brainstorm of `plan.brainstormRepo`. | `packages/agent-factory/src/plan/plan-store.ts:49-55` |
| [`planSpecifications`](plan/plan-store.ts.md#interface-planSpecifications) | function | ×2 | ×2 | The specifications of the plan store `plan` for its own repository, in brainstorm order; `not_found` without a plan… | `packages/agent-factory/src/plan/plan-store.ts:83-89` |
| [`planStandings`](plan/plan-standing.ts.md#interface-planStandings) | function | ×2 | ×2 | The standing of every plan record of `look`, by record id in brainstorm order; `wavesOfStore` holds the waves of every… | `packages/agent-factory/src/plan/plan-standing.ts:306-359` |
| [`planStoreWaves`](plan/plan-standing.ts.md#interface-planStoreWaves) | function | ×2 | ×2 | The waves of every store the plan records of `look` name, whatever their age or stage, by store; their events are not… | `packages/agent-factory/src/plan/plan-standing.ts:65-67` |
| [`readArchitectLog`](plan/architect.ts.md#interface-readArchitectLog) | function | ×2 | ×2 |  | `packages/agent-factory/src/plan/architect.ts:57-60` |
| [`recordDataSchema`](plan/brainstorm.ts.md#interface-recordDataSchema) | function | ×2 | ×2 | The schema of a write's `data`: the plan record's choices named by value, every other field left to its log. | `packages/agent-factory/src/plan/brainstorm.ts:399-408` |
| [`reportFindingTool`](plan/report-finding.ts.md#interface-reportFindingTool) | function | ×2 | ×3 | The tool as an agent with `categories` is shown it. | `packages/agent-factory/src/plan/report-finding.ts:48-57` |
| [`sessionBrainstormLook`](plan/brainstorm.ts.md#interface-sessionBrainstormLook) | function | ×2 | ×2 | The brainstorm of the session's mark; null for an ordinary session or a brainstorm without store (never creates one). | `packages/agent-factory/src/plan/brainstorm.ts:560-565` |
| [`sessionPlanViews`](plan/plan-views.ts.md#interface-sessionPlanViews) | function | ×2 | ×2 | The plans whose architect had a turn of the Pi session `origin`, chosen by their logs: no other plan's sessions are… | `packages/agent-factory/src/plan/plan-views.ts:94-101` |
| [`startApprovedPlan`](plan/plan-approval.ts.md#interface-startApprovedPlan) | function | ×2 | ×3 | Starts the approved plan `planName` of `brainstormRepo`'s brainstorm in the current release: its plan stores, the waves… | `packages/agent-factory/src/plan/plan-approval.ts:473-476` |
| [`workGraph`](plan/work-graph.ts.md#interface-workGraph) | function | ×2 | ×2 | Every plan, then every wave by plan, then every task by wave. | `packages/agent-factory/src/plan/work-graph.ts:202-214` |
| [`BrainstormRoleName`](plan/brainstorm.ts.md#interface-BrainstormRoleName) | type | ×1 | ×1 |  | `packages/agent-factory/src/plan/brainstorm.ts:235` |
| [`FEEDBACK_SPEC`](plan/feedback.ts.md#interface-FEEDBACK_SPEC) | constant | ×1 | ×1 |  | `packages/agent-factory/src/plan/feedback.ts:28-35` |
| [`FEEDBACK_TOOL`](plan/feedback.ts.md#interface-FEEDBACK_TOOL) | constant | ×1 | ×1 |  | `packages/agent-factory/src/plan/feedback.ts:18` |
| [`FeedbackParams`](plan/feedback.ts.md#interface-FeedbackParams) | type | ×1 | ×1 |  | `packages/agent-factory/src/plan/feedback.ts:26` |
| [`GoalDetails`](plan/graph.ts.md#interface-GoalDetails) | type | ×1 | ×4 | One goal in full: also of a landed, parked or cancelled plan. | `packages/agent-factory/src/plan/graph.ts:60-75` |
| [`GraphAnswer`](plan/graph.ts.md#interface-GraphAnswer) | type | ×1 | ×1 |  | `packages/agent-factory/src/plan/graph.ts:28-33` |
| [`GraphApplied`](plan/graph-apply.ts.md#interface-GraphApplied) | type | ×1 | ×1 |  | `packages/agent-factory/src/plan/graph-apply.ts:34-43` |
| [`GraphAuthor`](plan/graph-apply.ts.md#interface-GraphAuthor) | type | ×1 | ×2 |  | `packages/agent-factory/src/plan/graph-apply.ts:27-32` |
| [`GraphChange`](wave-graph/goal-batch.ts.md#interface-GraphChange) | re-export | ×1 | ×2 | from packages/agent-factory/src/wave-graph/goal-batch.ts | `packages/agent-factory/src/plan/graph-apply.ts:25` |
| [`GraphGoal`](plan/graph.ts.md#interface-GraphGoal) | type | ×1 | ×2 |  | `packages/agent-factory/src/plan/graph.ts:43-55` |
| [`GraphPlanInput`](plan/brainstorm-graph.ts.md#interface-GraphPlanInput) | type | ×1 | ×1 |  | `packages/agent-factory/src/plan/brainstorm-graph.ts:33` |
| [`GraphWaveInput`](plan/brainstorm-graph.ts.md#interface-GraphWaveInput) | type | ×1 | ×2 | `span` null before the wave started. | `packages/agent-factory/src/plan/brainstorm-graph.ts:27` |
| [`LandPlanStore`](plan/plan-landing.ts.md#interface-LandPlanStore) | type | ×1 | ×1 | `finishPlan` with the plan's report and card bound (`landPlanStore`, `views/plan-card.ts`), as the plan stage is handed… | `packages/agent-factory/src/plan/plan-landing.ts:79` |
| [`LandingScope`](plan/plan-landing.ts.md#interface-LandingScope) | type | ×1 | ×1 | What a landing covers first: the ids of the waves no earlier landing covered, and their owner entries it appended. | `packages/agent-factory/src/plan/plan-landing.ts:68` |
| [`PLAN_FIX_WAVES`](plan/plan-landing.ts.md#interface-PLAN_FIX_WAVES) | constant | ×1 | ×1 | How many fix waves a plan's landing stops declare, those for conflicts with the target not counted; past it a stop… | `packages/agent-factory/src/plan/plan-landing.ts:135` |
| [`PlannerRun`](plan/planner.ts.md#interface-PlannerRun) | type | ×1 | ×4 |  | `packages/agent-factory/src/plan/planner.ts:52-67` |
| [`PointOutcome`](plan/plan-points.ts.md#interface-PointOutcome) | type | ×1 | ×3 | What became of a point: its state on the plan's list and why the plan's minors task left it. | `packages/agent-factory/src/plan/plan-points.ts:142` |
| [`RelatedGoal`](plan/graph.ts.md#interface-RelatedGoal) | type | ×1 | ×4 |  | `packages/agent-factory/src/plan/graph.ts:77-80` |
| [`Surroundings`](plan/graph.ts.md#interface-Surroundings) | type | ×1 | ×1 |  | `packages/agent-factory/src/plan/graph.ts:82-86` |
| [`USER_OPS`](plan/brainstorm.ts.md#interface-USER_OPS) | constant | ×1 | ×1 |  | `packages/agent-factory/src/plan/brainstorm.ts:396` |
| [`WAVE_PLAN_STEPS`](plan/plan-store.ts.md#interface-WAVE_PLAN_STEPS) | constant | ×1 | ×2 | `wavePlanSteps` for a caller that only needs the goals to belong to the plan. | `packages/agent-factory/src/plan/plan-store.ts:226` |
| [`WorkTaskInput`](plan/work-graph.ts.md#interface-WorkTaskInput) | type | ×1 | ×1 | `reason`, `failure`: why the task is blocked (`TaskView`), null when unknown. | `packages/agent-factory/src/plan/work-graph.ts:31` |
| [`WorkWaveInput`](plan/work-graph.ts.md#interface-WorkWaveInput) | type | ×1 | ×1 | `isBuilt`: what `WaveFold` says. `isProofRunning`: its tasks may not start yet, the gate proof of its base runs.… | `packages/agent-factory/src/plan/work-graph.ts:37` |
| [`applyGraph`](plan/graph-apply.ts.md#interface-applyGraph) | function | ×1 | ×1 | Writes the batch and lets the factory act on it; `context.env` is the environment of the runners that starts. | `packages/agent-factory/src/plan/graph-apply.ts:57-67` |
| [`approvalPlanName`](plan/plan-approval.ts.md#interface-approvalPlanName) | function | ×1 | ×1 | The plan name a written plan or specification item belongs to; undefined for any other record or a purge. | `packages/agent-factory/src/plan/plan-approval.ts:573-576` |
| [`approvingBrainstorm`](plan/brainstorm.ts.md#interface-approvingBrainstorm) | function | ×1 | ×1 | The brainstorm of `repo` as the session `origin` writes it, an approval storing `approvalTarget`'s branch with the plan. | `packages/agent-factory/src/plan/brainstorm.ts:447-449` |
| [`architectNoticePlans`](plan/plan-views.ts.md#interface-architectNoticePlans) | function | ×1 | ×1 | Those of `plans` whose architect's latest turn is of the Pi session `origin`. | `packages/agent-factory/src/plan/plan-views.ts:89-91` |
| [`architectsDir`](plan/architect.ts.md#interface-architectsDir) | constant | ×1 | ×1 |  | `packages/agent-factory/src/plan/architect.ts:50` |
| [`brainstormOf`](plan/brainstorm.ts.md#interface-brainstormOf) | function | ×1 | ×1 |  | `packages/agent-factory/src/plan/brainstorm.ts:437-444` |
| [`checkArchitectDone`](plan/architecture-result.ts.md#interface-checkArchitectDone) | constant | ×1 | ×1 |  | `packages/agent-factory/src/plan/architecture-result.ts:9-17` |
| [`checkPlannerDone`](plan/planner.ts.md#interface-checkPlannerDone) | constant | ×1 | ×1 | Each id in `goals` is a specification of the repository's brainstorm. | `packages/agent-factory/src/plan/planner.ts:268-276` |
| [`closePoints`](plan/plan-points.ts.md#interface-closePoints) | function | ×1 | ×1 |  | `packages/agent-factory/src/plan/plan-points.ts:299-308` |
| [`closingMinorsTask`](plan/plan-points.ts.md#interface-closingMinorsTask) | function | ×1 | ×1 | The closing minors task of `fold`, its plan's last wave about to merge (contract minors-carry): every open minor point… | `packages/agent-factory/src/plan/plan-points.ts:279-294` |
| [`createPlanStore`](plan/plan-store.ts.md#interface-createPlanStore) | function | ×1 | ×1 | The plan store `&lt;basename(repo)>/&lt;planName>` with its central branch `planName` off `target`, by default the branch… | `packages/agent-factory/src/plan/plan-store.ts:135-151` |
| [`dependenciesByHand`](plan/plan-startable.ts.md#interface-dependenciesByHand) | function | ×1 | ×1 | `waveDependencies` of a wave `waves.start` declares by hand for the goals `goalIds`; refused while an upstream in… | `packages/agent-factory/src/plan/plan-startable.ts:146-157` |
| [`feedbackFinding`](plan/feedback.ts.md#interface-feedbackFinding) | function | ×1 | ×1 | The finding a piece of feedback is stored as. It has no evidence, so only `importFindings` takes it. | `packages/agent-factory/src/plan/feedback.ts:38-44` |
| [`findingPointId`](plan/plan-points.ts.md#interface-findingPointId) | function | ×1 | ×1 | The id the medium `finding` has on the plan's list; `task`: the key of the task its review judged, null: the wave's own… | `packages/agent-factory/src/plan/plan-points.ts:65-67` |
| [`finishPlan`](plan/plan-landing.ts.md#interface-finishPlan) | function | ×1 | ×1 | Lands the central branch on the plan's target with `landCentral`: its tip proven green first (`proveCentral`). A… | `packages/agent-factory/src/plan/plan-landing.ts:85-99` |
| [`fromParam`](plan/brainstorm.ts.md#interface-fromParam) | function | ×1 | ×1 | The checked `from` ids: each a live idea or decision of the brainstorm the caller's session has open (else the task… | `packages/agent-factory/src/plan/brainstorm.ts:568-580` |
| [`isPlanLanded`](plan/plan-store.ts.md#interface-isPlanLanded) | function | ×1 | ×1 | `isLandedWith` for a caller that has not read the store's waves: it reads every wave record. | `packages/agent-factory/src/plan/plan-store.ts:297-301` |
| [`landFinishedPlan`](plan/plan-stage.ts.md#interface-landFinishedPlan) | function | ×1 | ×1 | Runs the plan's approval first, so a dependent it declares keeps the plan open; a failed approval is noted and the… | `packages/agent-factory/src/plan/plan-stage.ts:48-57` |
| [`lastLandingCovers`](plan/plan-state.ts.md#interface-lastLandingCovers) | function | ×1 | ×1 | Whether the plan's last landing covers a wave declared at `declaredAt`: it waits for all of the plan's waves to be… | `packages/agent-factory/src/plan/plan-state.ts:90-92` |
| [`ownerNotesPath`](plan/owner-notes.ts.md#interface-ownerNotesPath) | constant | ×1 | ×1 |  | `packages/agent-factory/src/plan/owner-notes.ts:25` |
| [`planCentral`](plan/plan-store.ts.md#interface-planCentral) | constant | ×1 | ×1 | The plan's central branch as the shared code of `central-worktree/` takes it. | `packages/agent-factory/src/plan/plan-store.ts:154` |
| [`planChat`](plan/report-finding.ts.md#interface-planChat) | function | ×1 | ×1 | The chat the plan of the store `plan` came from; undefined when the store is no plan or its records name none. | `packages/agent-factory/src/plan/report-finding.ts:149-155` |
| [`planLook`](plan/plan-views.ts.md#interface-planLook) | function | ×1 | ×1 | `planView` and the time of the last fact its records hold of each agent's run, by handle: the architect's last ended… | `packages/agent-factory/src/plan/plan-views.ts:24-37` |
| [`planStatusOf`](plan/plan-standing.ts.md#interface-planStatusOf) | function | ×1 | ×1 | The status of `plan` in the relation graph, its stores each with their waves in `wavesOfStore`. | `packages/agent-factory/src/plan/plan-standing.ts:125-136` |
| [`plannerRunsOf`](plan/planner.ts.md#interface-plannerRunsOf) | function | ×1 | ×1 | Every run `origin` started, in any repository; a repository whose records do not read is skipped. | `packages/agent-factory/src/plan/planner.ts:150-156` |
| [`plannersDir`](plan/planner.ts.md#interface-plannersDir) | constant | ×1 | ×1 |  | `packages/agent-factory/src/plan/planner.ts:78` |
| [`pointOutcomes`](plan/plan-points.ts.md#interface-pointOutcomes) | function | ×1 | ×1 | Every point ever on the plan's list by its id, dropped ones included. | `packages/agent-factory/src/plan/plan-points.ts:145-148` |
| [`readGoal`](plan/graph.ts.md#interface-readGoal) | function | ×1 | ×1 | `not_found` for an id of no live specification. | `packages/agent-factory/src/plan/graph.ts:214-219` |
| [`readGraph`](plan/graph.ts.md#interface-readGraph) | function | ×1 | ×1 |  | `packages/agent-factory/src/plan/graph.ts:159-180` |
| [`readPlannerRun`](plan/planner.ts.md#interface-readPlannerRun) | function | ×1 | ×1 | The latest planner run of the repository; null before its first. | `packages/agent-factory/src/plan/planner.ts:139-141` |
| [`readSurroundings`](plan/graph.ts.md#interface-readSurroundings) | function | ×1 | ×1 | What surrounds a wave of the plan store `store` that serves `goalIds` (empty: a wave without goals). `neededGoalIds`:… | `packages/agent-factory/src/plan/graph.ts:235-257` |
| [`recordGraph`](plan/brainstorm-graph.ts.md#interface-recordGraph) | function | ×1 | ×1 | The graph of the brainstorm records alone, without the work they reached. | `packages/agent-factory/src/plan/brainstorm-graph.ts:202-204` |
| [`recordWavePoints`](plan/plan-points.ts.md#interface-recordWavePoints) | function | ×1 | ×1 | Appends the wave's points to its plan's list, settles the points its done minors tasks were given and carries its open… | `packages/agent-factory/src/plan/plan-points.ts:259-270` |
| [`reportAgentFinding`](plan/report-finding.ts.md#interface-reportAgentFinding) | function | ×1 | ×1 | Stores the report of a factory agent in its repository's log; answers the text for the agent. | `packages/agent-factory/src/plan/report-finding.ts:94-100` |
| [`reportThreadFeedback`](plan/report-finding.ts.md#interface-reportThreadFeedback) | function | ×1 | ×1 | Stores a call of the old tool `feedback` of the engine thread `session`; answers the text for the agent. | `packages/agent-factory/src/plan/report-finding.ts:73-85` |
| [`reportThreadFinding`](plan/report-finding.ts.md#interface-reportThreadFinding) | function | ×1 | ×1 | Stores the report of the engine thread `session`; answers the text for the agent. | `packages/agent-factory/src/plan/report-finding.ts:67-70` |
| [`requireSpecificationEditable`](plan/plan-approval.ts.md#interface-requireSpecificationEditable) | function | ×1 | ×1 | Throws `refused` when `changes` may not be written to the specification `id`: | `packages/agent-factory/src/plan/plan-approval.ts:226-246` |
| [`sessionsOf`](plan/brainstorm.ts.md#interface-sessionsOf) | function | ×1 | ×2 | The sessions a record's values name; none for a record older than the field. | `packages/agent-factory/src/plan/brainstorm.ts:91-93` |
| [`startDuePlans`](plan/plan-due.ts.md#interface-startDuePlans) | function | ×1 | ×1 | Starts every due plan of `brainstormRepo`'s brainstorm in the current release, each as its own session; none without a… | `packages/agent-factory/src/plan/plan-due.ts:57-59` |
| [`startPlanner`](plan/planner.ts.md#interface-startPlanner) | function | ×1 | ×1 | Starts a planner run in the background; `busy` while one runs in the repository. | `packages/agent-factory/src/plan/planner.ts:201-219` |
| [`stopPlan`](plan/plan-approval.ts.md#interface-stopPlan) | function | ×1 | ×1 | Stops the started plan `planId`: its open waves are cancelled and it is an unapproved plan again (`plans.stop`). | `packages/agent-factory/src/plan/plan-approval.ts:643-669` |
| [`supervisorIn`](plan/plan-supervisors.ts.md#interface-supervisorIn) | re-export | ×1 | ×1 | from packages/agent-factory/src/plan/plan-supervisors.ts | `packages/agent-factory/src/plan/message-kinds.ts:28` |
| [`supervisorIn`](plan/plan-supervisors.ts.md#interface-supervisorIn) | function | ×1 | ×1 | The session that supervises in the private pool `pool` now, null when nobody does. Rejects when it cannot be found out. | `packages/agent-factory/src/plan/plan-supervisors.ts:91-101` |
| [`syncedPlans`](plan/sync-facts.ts.md#interface-syncedPlans) | constant | ×1 | ×1 | The hooks of the plans, found through the waves that name them. | `packages/agent-factory/src/plan/sync-facts.ts:27-33` |
| [`taskWork`](plan/report-finding.ts.md#interface-taskWork) | constant | ×1 | ×1 |  | `packages/agent-factory/src/plan/report-finding.ts:126` |
| [`threadFindingCategories`](plan/report-finding.ts.md#interface-threadFindingCategories) | function | ×1 | ×1 | The categories the thread `session` was launched with. | `packages/agent-factory/src/plan/report-finding.ts:62-64` |
| [`wavesOfPlan`](plan/plan-store.ts.md#interface-wavesOfPlan) | function | ×1 | ×1 | The waves of the plan, oldest first. | `packages/agent-factory/src/plan/plan-store.ts:264-266` |
| [`withLinksChanged`](plan/link-changes.ts.md#interface-withLinksChanged) | function | ×1 | ×1 | Runs `write`, one write of the brainstorm, then `linksChanged` for the goals whose links or plan it changed, also when… | `packages/agent-factory/src/plan/link-changes.ts:45-58` |
| [`withPlanRecordsLock`](plan/brainstorm.ts.md#interface-withPlanRecordsLock) | function | ×1 | ×1 | Runs `run` while no other process starts a plan of `repo`'s brainstorm, writes a plan's approval or name, or gives one… | `packages/agent-factory/src/plan/brainstorm.ts:431-433` |

**`readPlanState`** · `packages/agent-factory/src/plan/plan-state.ts:65-69` · function · ×9 files · ×11 uses

```ts
export async function readPlanState(store: string): Promise<PlanState | null>
```

The kept fold of `store`; null when the store is no plan.

**`requireBrainstorm`** · `packages/agent-factory/src/plan/brainstorm.ts:494-497` · function · ×8 files · ×10 uses

```ts
export function requireBrainstorm(repo: string): Brainstorm
```

The brainstorm of `repo`; `not_found` when it has no brainstorm store.

**`findBrainstorm`** · `packages/agent-factory/src/plan/brainstorm.ts:489-491` · function · ×7 files · ×8 uses

```ts
export function findBrainstorm(repo: string): Brainstorm | null
```

The brainstorm of `repo`, or null when it has no brainstorm store.

**`Brainstorm`** · `packages/agent-factory/src/plan/brainstorm.ts:378-393` · type · ×6 files · ×11 uses

```ts
export type Brainstorm
```

**`brainstormSession`** · `packages/agent-factory/src/plan/brainstorm.ts:520-528` · function · ×6 files · ×8 uses

```ts
export function brainstormSession(origin: string): BrainstormMark | null
```

The brainstorm `origin` opened, null for an ordinary session.

**`openBrainstorm`** · `packages/agent-factory/src/plan/brainstorm.ts:481-486` · function · ×6 files · ×7 uses

```ts
export async function openBrainstorm(repo: string, origin?: string): Promise<Brainstorm>
```

The brainstorm of `repo` (its primary checkout), its store created when missing; with `origin`, each add is stamped as that session's.

**`syncRecords`** · `packages/agent-factory/src/plan/sync-facts.ts:24` · constant · ×4 files · ×4 uses

```ts
export const syncRecords: SyncRecords
```

**`MESSAGE_KINDS`** · `packages/agent-factory/src/plan/message-kinds.ts:304` · constant · ×3 files · ×3 uses

```ts
export const MESSAGE_KINDS: readonly PoolKind[]
```

Every kind of pool of the factory, in the order an agent's pools are listed.

**`planView`** · `packages/agent-factory/src/plan/plan-views.ts:16-18` · function · ×3 files · ×3 uses

```ts
export async function planView(store: string): Promise<PlanView | null>
```

The plan's agents of `store`, null when it has neither an architect turn nor a scout.

**`specificationMarkdown`** · `packages/agent-factory/src/plan/plan-store.ts:117-121` · function · ×3 files · ×3 uses

```ts
export function specificationMarkdown(specification: PlanSpecification): string
```

What was asked of one specification as markdown, a wave's `goal`: its heading, its own id as `From`, then Today,
Requirements and Constraints as bullets, each only with entries.
- The approval compares an open wave's goal with this render: any change of it changes every open wave's goal

**`supervisorOf`** · `packages/agent-factory/src/plan/plan-supervisors.ts:104` · constant · ×3 files · ×3 uses

```ts
export const supervisorOf
```

The session that supervises the plan: the one the factory starts it as.

**`ArchitectEvent`** · `packages/agent-factory/src/plan/architect.ts:43-47` · type · ×2 files · ×2 uses

```ts
export type ArchitectEvent
```

**`GraphAgentInput`** · `packages/agent-factory/src/plan/brainstorm-graph.ts:38` · type · ×2 files · ×3 uses

```ts
export type GraphAgentInput
```

An agent's run belongs to its plan (`planName`) or to the wave or task `parentId`. `lastFact`: the time of the last
fact its records hold of its run, null when they hold none.

**`GraphTaskInput`** · `packages/agent-factory/src/plan/brainstorm-graph.ts:25` · type · ×2 files · ×3 uses

```ts
export type GraphTaskInput
```

`span` null before the task started; `commit` once its change merged.

**`PlanStanding`** · `packages/agent-factory/src/plan/plan-standing.ts:53` · type · ×2 files · ×2 uses

```ts
export type PlanStanding
```

`why`: what a `stuck` plan needs or a `waiting` one waits for, else null. `after`: the live plans its goals link to.
`waitsFor`: the waves it waits for, also those of stores no plan record of the brainstorm names.

**`Point`** · `packages/agent-factory/src/plan/plan-points.ts:33-49` · interface · ×2 files · ×4 uses

```ts
export interface Point
```

Something a reviewer or coder noted, as a plan's list keeps it.

**`WAVE_RETRY_STEPS`** · `packages/agent-factory/src/plan/plan-store.ts:261` · constant · ×2 files · ×3 uses

```ts
export const WAVE_RETRY_STEPS: RetryPlanSteps
```

The plan steps of retrying a wave, handed to `retryWave` and `retryOnGreenTarget`.

**`appendPlanEvent`** · `packages/agent-factory/src/plan/plan-state.ts:75-87` · function · ×2 files · ×2 uses

```ts
export async function appendPlanEvent(store: string, event: NewPlanEvent | ((state: PlanState | null) => Promise<NewPlanEvent | null>)): Promise<PlanState | null>
```

Appends one event under the log's lock; the Log steps its kept fold with it. `event` may be a function of the
current state (a compare-and-append): null appends nothing. Answers the state after it.

**`brainstormGraph`** · `packages/agent-factory/src/plan/brainstorm-graph.ts:60-199` · function · ×2 files · ×2 uses

```ts
export function brainstormGraph(input: BrainstormGraphInput): BrainstormGraph
```

**`landedCommits`** · `packages/agent-factory/src/plan/sync-facts.ts:22` · constant · ×2 files · ×2 uses

```ts
export const landedCommits: LandedCommits
```

**`livePlans`** · `packages/agent-factory/src/plan/plan-supervisors.ts:113-126` · function · ×2 files · ×2 uses

```ts
export async function livePlans(brainstorm: Brainstorm, plans: readonly Item[]): Promise<Item[]>
```

Those of `plans`, records of `brainstorm`, that are neither landed nor cancelled, in the given order.

**`lookBrainstorm`** · `packages/agent-factory/src/plan/brainstorm.ts:553-557` · function · ×2 files · ×3 uses

```ts
export async function lookBrainstorm(brainstorm: Brainstorm): Promise<BrainstormLook>
```

Every log of the brainstorm as the user sees it.

**`markBrainstormSession`** · `packages/agent-factory/src/plan/brainstorm.ts:511-517` · function · ×2 files · ×2 uses

```ts
export async function markBrainstormSession(origin: string, repo: string): Promise<BrainstormMark & { seqs: Record<BrainstormRecordName, number> }>
```

Make `origin` a factory session of the brainstorm of `repo`, with each log's last seq as its baseline; a later call overwrites: a session works with the brainstorm it opened last.

**`planNamesByStore`** · `packages/agent-factory/src/plan/plan-store.ts:32-38` · function · ×2 files · ×2 uses

```ts
export function planNamesByStore(planRecords: readonly Item[]): Map<string, string>
```

The plan name each store in the plan records' `factory_plans` belongs to: that of the first record claiming it.

**`planPoints`** · `packages/agent-factory/src/plan/plan-points.ts:135-139` · function · ×2 files · ×2 uses

```ts
export async function planPoints(store: string): Promise<Point[]>
```

The plan's list: every point of its waves but the dropped ones, oldest first.

**`planRecordOf`** · `packages/agent-factory/src/plan/plan-store.ts:49-55` · function · ×2 files · ×2 uses

```ts
export async function planRecordOf(plan: PlanState): Promise<{ brainstorm: Brainstorm; record: Item }>
```

The plan record of `plan` in the brainstorm of `plan.brainstormRepo`.

**`planSpecifications`** · `packages/agent-factory/src/plan/plan-store.ts:83-89` · function · ×2 files · ×2 uses

```ts
export async function planSpecifications(plan: string): Promise<PlanSpecification[]>
```

The specifications of the plan store `plan` for its own repository, in brainstorm order; `not_found` without a plan record.

**`planStandings`** · `packages/agent-factory/src/plan/plan-standing.ts:306-359` · function · ×2 files · ×2 uses

```ts
export async function planStandings(brainstorm: Brainstorm, look: BrainstormLook, wavesOfStore: WavesOfStore): Promise<Map<string, PlanStanding>>
```

The standing of every plan record of `look`, by record id in brainstorm order; `wavesOfStore` holds the waves of
every store the records name (`planStoreWaves`).

**`planStoreWaves`** · `packages/agent-factory/src/plan/plan-standing.ts:65-67` · function · ×2 files · ×2 uses

```ts
export async function planStoreWaves(look: BrainstormLook): Promise<Map<string, FoldedWave[]>>
```

The waves of every store the plan records of `look` name, whatever their age or stage, by store; their events are not read.

**`readArchitectLog`** · `packages/agent-factory/src/plan/architect.ts:57-60` · function · ×2 files · ×2 uses

```ts
export async function readArchitectLog(store: string): Promise<ArchitectEvent[]>
```

**`recordDataSchema`** · `packages/agent-factory/src/plan/brainstorm.ts:399-408` · function · ×2 files · ×2 uses

```ts
export function recordDataSchema(description: string)
```

The schema of a write's `data`: the plan record's choices named by value, every other field left to its log.

**`reportFindingTool`** · `packages/agent-factory/src/plan/report-finding.ts:48-57` · function · ×2 files · ×3 uses

```ts
export function reportFindingTool(categories: FindingCategories)
```

The tool as an agent with `categories` is shown it.

**`sessionBrainstormLook`** · `packages/agent-factory/src/plan/brainstorm.ts:560-565` · function · ×2 files · ×2 uses

```ts
export async function sessionBrainstormLook(origin: string): Promise<BrainstormLook | null>
```

The brainstorm of the session's mark; null for an ordinary session or a brainstorm without store (never creates one).

**`sessionPlanViews`** · `packages/agent-factory/src/plan/plan-views.ts:94-101` · function · ×2 files · ×2 uses

```ts
export async function sessionPlanViews(origin: string): Promise<PlanView[]>
```

The plans whose architect had a turn of the Pi session `origin`, chosen by their logs: no other plan's sessions are read.

**`startApprovedPlan`** · `packages/agent-factory/src/plan/plan-approval.ts:473-476` · function · ×2 files · ×3 uses

```ts
export async function startApprovedPlan(brainstormRepo: string, planName: string, context: { origin?: string; env?: RunnerEnv }): Promise<PlanStart>
```

Starts the approved plan `planName` of `brainstormRepo`'s brainstorm in the current release: its plan stores, the
waves its specifications may have now, and their changed goals on the waves they have. Idempotent; a repeated call
completes a start that was cut off.

**`workGraph`** · `packages/agent-factory/src/plan/work-graph.ts:202-214` · function · ×2 files · ×2 uses

```ts
export function workGraph(input: WorkGraphInput): WorkGraph
```

Every plan, then every wave by plan, then every task by wave.

**`BrainstormRoleName`** · `packages/agent-factory/src/plan/brainstorm.ts:235` · type · ×1 files · ×1 uses

```ts
export type BrainstormRoleName
```

**`FEEDBACK_SPEC`** · `packages/agent-factory/src/plan/feedback.ts:28-35` · constant · ×1 files · ×1 uses

```ts
export const FEEDBACK_SPEC
```

**`FEEDBACK_TOOL`** · `packages/agent-factory/src/plan/feedback.ts:18` · constant · ×1 files · ×1 uses

```ts
export const FEEDBACK_TOOL
```

**`FeedbackParams`** · `packages/agent-factory/src/plan/feedback.ts:26` · type · ×1 files · ×1 uses

```ts
export type FeedbackParams
```

**`GoalDetails`** · `packages/agent-factory/src/plan/graph.ts:60-75` · type · ×1 files · ×4 uses

```ts
export type GoalDetails
```

One goal in full: also of a landed, parked or cancelled plan.

**`GraphAnswer`** · `packages/agent-factory/src/plan/graph.ts:28-33` · type · ×1 files · ×1 uses

```ts
export type GraphAnswer
```

**`GraphApplied`** · `packages/agent-factory/src/plan/graph-apply.ts:34-43` · type · ×1 files · ×1 uses

```ts
export type GraphApplied
```

**`GraphAuthor`** · `packages/agent-factory/src/plan/graph-apply.ts:27-32` · type · ×1 files · ×2 uses

```ts
export type GraphAuthor
```

**`GraphChange`** · `packages/agent-factory/src/plan/graph-apply.ts:25` · re-export · ×1 files · ×2 uses

Defined in [`packages/agent-factory/src/wave-graph/goal-batch.ts`](wave-graph/goal-batch.ts.md#interface-GraphChange)

**`GraphGoal`** · `packages/agent-factory/src/plan/graph.ts:43-55` · type · ×1 files · ×2 uses

```ts
export type GraphGoal
```

**`GraphPlanInput`** · `packages/agent-factory/src/plan/brainstorm-graph.ts:33` · type · ×1 files · ×1 uses

```ts
export type GraphPlanInput
```

**`GraphWaveInput`** · `packages/agent-factory/src/plan/brainstorm-graph.ts:27` · type · ×1 files · ×2 uses

```ts
export type GraphWaveInput
```

`span` null before the wave started.

**`LandPlanStore`** · `packages/agent-factory/src/plan/plan-landing.ts:79` · type · ×1 files · ×1 uses

```ts
export type LandPlanStore
```

`finishPlan` with the plan's report and card bound (`landPlanStore`, `views/plan-card.ts`), as the plan stage is handed it.

**`LandingScope`** · `packages/agent-factory/src/plan/plan-landing.ts:68` · type · ×1 files · ×1 uses

```ts
export type LandingScope
```

What a landing covers first: the ids of the waves no earlier landing covered, and their owner entries it appended.

**`PLAN_FIX_WAVES`** · `packages/agent-factory/src/plan/plan-landing.ts:135` · constant · ×1 files · ×1 uses

```ts
export const PLAN_FIX_WAVES
```

How many fix waves a plan's landing stops declare, those for conflicts with the target not counted; past it a stop fails the landing.

**`PlannerRun`** · `packages/agent-factory/src/plan/planner.ts:52-67` · type · ×1 files · ×4 uses

```ts
export type PlannerRun
```

**`PointOutcome`** · `packages/agent-factory/src/plan/plan-points.ts:142` · type · ×1 files · ×3 uses

```ts
export type PointOutcome
```

What became of a point: its state on the plan's list and why the plan's minors task left it.

**`RelatedGoal`** · `packages/agent-factory/src/plan/graph.ts:77-80` · type · ×1 files · ×4 uses

```ts
export type RelatedGoal
```

**`Surroundings`** · `packages/agent-factory/src/plan/graph.ts:82-86` · type · ×1 files · ×1 uses

```ts
export type Surroundings
```

**`USER_OPS`** · `packages/agent-factory/src/plan/brainstorm.ts:396` · constant · ×1 files · ×1 uses

```ts
export const USER_OPS: ("add" | "edit" | "purge")[]
```

**`WAVE_PLAN_STEPS`** · `packages/agent-factory/src/plan/plan-store.ts:226` · constant · ×1 files · ×2 uses

```ts
export const WAVE_PLAN_STEPS
```

`wavePlanSteps` for a caller that only needs the goals to belong to the plan.

**`WorkTaskInput`** · `packages/agent-factory/src/plan/work-graph.ts:31` · type · ×1 files · ×1 uses

```ts
export type WorkTaskInput
```

`reason`, `failure`: why the task is blocked (`TaskView`), null when unknown.

**`WorkWaveInput`** · `packages/agent-factory/src/plan/work-graph.ts:37` · type · ×1 files · ×1 uses

```ts
export type WorkWaveInput
```

`isBuilt`: what `WaveFold` says. `isProofRunning`: its tasks may not start yet, the gate proof of its base runs.
`after` is read only of a final wave without goals; any other wave's links are its `upstreams` or its goals'.

**`applyGraph`** · `packages/agent-factory/src/plan/graph-apply.ts:57-67` · function · ×1 files · ×1 uses

```ts
export async function applyGraph(repo: string, batch: GraphBatch, author: GraphAuthor, { env }: { env?: RunnerEnv }): Promise<GraphApplied>
```

Writes the batch and lets the factory act on it; `context.env` is the environment of the runners that starts.

**`approvalPlanName`** · `packages/agent-factory/src/plan/plan-approval.ts:573-576` · function · ×1 files · ×1 uses

```ts
export function approvalPlanName(record: string, item: Item | null): string | undefined
```

The plan name a written plan or specification item belongs to; undefined for any other record or a purge.

**`approvingBrainstorm`** · `packages/agent-factory/src/plan/brainstorm.ts:447-449` · function · ×1 files · ×1 uses

```ts
export function approvingBrainstorm(repo: string, origin: string, approvalTarget: ApprovalTarget): Brainstorm
```

The brainstorm of `repo` as the session `origin` writes it, an approval storing `approvalTarget`'s branch with the plan.

**`architectNoticePlans`** · `packages/agent-factory/src/plan/plan-views.ts:89-91` · function · ×1 files · ×1 uses

```ts
export function architectNoticePlans(plans: readonly PlanView[], origin: string): PlanView[]
```

Those of `plans` whose architect's latest turn is of the Pi session `origin`.

**`architectsDir`** · `packages/agent-factory/src/plan/architect.ts:50` · constant · ×1 files · ×1 uses

```ts
export const architectsDir
```

**`brainstormOf`** · `packages/agent-factory/src/plan/brainstorm.ts:437-444` · function · ×1 files · ×1 uses

```ts
export function brainstormOf(repo: string, origin: string | null): Brainstorm
```

**`checkArchitectDone`** · `packages/agent-factory/src/plan/architecture-result.ts:9-17` · constant · ×1 files · ×1 uses

```ts
export const checkArchitectDone
```

**`checkPlannerDone`** · `packages/agent-factory/src/plan/planner.ts:268-276` · constant · ×1 files · ×1 uses

```ts
export const checkPlannerDone
```

Each id in `goals` is a specification of the repository's brainstorm.

**`closePoints`** · `packages/agent-factory/src/plan/plan-points.ts:299-308` · function · ×1 files · ×1 uses

```ts
export async function closePoints(store: string, pointIds: readonly string[], dropped: boolean): Promise<ClosedPoints>
```

**`closingMinorsTask`** · `packages/agent-factory/src/plan/plan-points.ts:279-294` · function · ×1 files · ×1 uses

```ts
export async function closingMinorsTask(fold: WaveFold, pending: readonly NewWaveEvent[]): Promise<{ key: string; events: NewWaveEvent[] } | null>
```

The closing minors task of `fold`, its plan's last wave about to merge (contract minors-carry): every open minor
point of the store without a why and the wave's own medium findings so far, but those a done minors task of the wave
answered. Null without a plan record, with `fixMinors` off, while another wave of the store is not final, or with no
point left. `pending`: the events the stage choice will append, not yet in the log; the medium findings of a `review`
among them count as the wave's own. The caller checks that the wave has no closing task yet (`hasClosingMinorsTask`).

**`createPlanStore`** · `packages/agent-factory/src/plan/plan-store.ts:135-151` · function · ×1 files · ×1 uses

```ts
export async function createPlanStore(repo: string, planName: string, brainstormRepo: string, origin: string | undefined, givenTarget?: string): Promise<PlanState>
```

The plan store `<basename(repo)>/<planName>` with its central branch `planName` off `target`, by default the
branch checked out in `repo`, its worktree and plan log. Replaces what a creation that was cut off left, `refused` when work
lies in it; the caller holds the claim on the store.

**`dependenciesByHand`** · `packages/agent-factory/src/plan/plan-startable.ts:146-157` · function · ×1 files · ×1 uses

```ts
export async function dependenciesByHand(store: string, goalIds: readonly string[]): Promise<WaveDependency[] | undefined>
```

`waveDependencies` of a wave `waves.start` declares by hand for the goals `goalIds`; refused while an upstream in another
repository holds its declaration. Undefined when `store` is no plan store, which the declaration refuses.

**`feedbackFinding`** · `packages/agent-factory/src/plan/feedback.ts:38-44` · function · ×1 files · ×1 uses

```ts
export function feedbackFinding({ what, cost, suggestion }: Pick<FeedbackParams, "what" | "cost" | "suggestion">): FindingReport
```

The finding a piece of feedback is stored as. It has no evidence, so only `importFindings` takes it.

**`findingPointId`** · `packages/agent-factory/src/plan/plan-points.ts:65-67` · function · ×1 files · ×1 uses

```ts
export function findingPointId(waveId: string, task: string | null, finding: Finding): string
```

The id the medium `finding` has on the plan's list; `task`: the key of the task its review judged, null: the wave's own review.

**`finishPlan`** · `packages/agent-factory/src/plan/plan-landing.ts:85-99` · function · ×1 files · ×1 uses

```ts
export async function finishPlan(plan: string, caller: LandingCaller): Promise<PlanLanding>
```

Lands the central branch on the plan's target with `landCentral`: its tip proven green
first (`proveCentral`). A central branch behind the target gets it merged in, which the merge gates then run on.

**`fromParam`** · `packages/agent-factory/src/plan/brainstorm.ts:568-580` · function · ×1 files · ×1 uses

```ts
export async function fromParam(repo: string, value: string[] | undefined, origin: string | null): Promise<string[] | undefined>
```

The checked `from` ids: each a live idea or decision of the brainstorm the caller's session has open (else the task repo's); undefined when absent or empty.

**`isPlanLanded`** · `packages/agent-factory/src/plan/plan-store.ts:297-301` · function · ×1 files · ×1 uses

```ts
export async function isPlanLanded(store: string): Promise<boolean>
```

`isLandedWith` for a caller that has not read the store's waves: it reads every wave record.

**`landFinishedPlan`** · `packages/agent-factory/src/plan/plan-stage.ts:48-57` · function · ×1 files · ×1 uses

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

**`lastLandingCovers`** · `packages/agent-factory/src/plan/plan-state.ts:90-92` · function · ×1 files · ×1 uses

```ts
export function lastLandingCovers({ landed }: Pick<PlanState, "landed">, declaredAt: string): boolean
```

Whether the plan's last landing covers a wave declared at `declaredAt`: it waits for all of the plan's waves to be final, so it covers each declared until it read them.

**`ownerNotesPath`** · `packages/agent-factory/src/plan/owner-notes.ts:25` · constant · ×1 files · ×1 uses

```ts
export const ownerNotesPath
```

**`planCentral`** · `packages/agent-factory/src/plan/plan-store.ts:154` · constant · ×1 files · ×1 uses

```ts
export const planCentral
```

The plan's central branch as the shared code of `central-worktree/` takes it.

**`planChat`** · `packages/agent-factory/src/plan/report-finding.ts:149-155` · function · ×1 files · ×1 uses

```ts
export async function planChat(plan: string): Promise<string | undefined>
```

The chat the plan of the store `plan` came from; undefined when the store is no plan or its records name none.

**`planLook`** · `packages/agent-factory/src/plan/plan-views.ts:24-37` · function · ×1 files · ×1 uses

```ts
export async function planLook(store: string): Promise<{ view: PlanView; lastFacts: Map<string, string> } | null>
```

`planView` and the time of the last fact its records hold of each agent's run, by handle: the architect's last ended
turn, each scout's end; an agent without one is absent.

**`planStatusOf`** · `packages/agent-factory/src/plan/plan-standing.ts:125-136` · function · ×1 files · ×1 uses

```ts
export async function planStatusOf(brainstorm: Brainstorm, plan: PlanParts, wavesOfStore: WavesOfStore): Promise<PlanStatus>
```

The status of `plan` in the relation graph, its stores each with their waves in `wavesOfStore`.

**`plannerRunsOf`** · `packages/agent-factory/src/plan/planner.ts:150-156` · function · ×1 files · ×1 uses

```ts
export async function plannerRunsOf(origin: string): Promise<PlannerRun[]>
```

Every run `origin` started, in any repository; a repository whose records do not read is skipped.

**`plannersDir`** · `packages/agent-factory/src/plan/planner.ts:78` · constant · ×1 files · ×1 uses

```ts
export const plannersDir
```

**`pointOutcomes`** · `packages/agent-factory/src/plan/plan-points.ts:145-148` · function · ×1 files · ×1 uses

```ts
export async function pointOutcomes(store: string): Promise<Map<string, PointOutcome>>
```

Every point ever on the plan's list by its id, dropped ones included.

**`readGoal`** · `packages/agent-factory/src/plan/graph.ts:214-219` · function · ×1 files · ×1 uses

```ts
export async function readGoal(brainstorm: Brainstorm, goalId: string): Promise<GoalDetails>
```

`not_found` for an id of no live specification.

**`readGraph`** · `packages/agent-factory/src/plan/graph.ts:159-180` · function · ×1 files · ×1 uses

```ts
export async function readGraph(brainstorm: Brainstorm): Promise<GraphAnswer>
```

**`readPlannerRun`** · `packages/agent-factory/src/plan/planner.ts:139-141` · function · ×1 files · ×1 uses

```ts
export async function readPlannerRun(repo: string): Promise<PlannerRun | null>
```

The latest planner run of the repository; null before its first.

**`readSurroundings`** · `packages/agent-factory/src/plan/graph.ts:235-257` · function · ×1 files · ×1 uses

```ts
export async function readSurroundings(brainstorm: Brainstorm, store: string, goalIds: readonly string[], neededGoalIds: readonly string[] = []): Promise<Surroundings>
```

What surrounds a wave of the plan store `store` that serves `goalIds` (empty: a wave without goals).
`neededGoalIds`: the goals a wave without goals comes after; they and what they wait for are upstream.

**`recordGraph`** · `packages/agent-factory/src/plan/brainstorm-graph.ts:202-204` · function · ×1 files · ×1 uses

```ts
export function recordGraph(logs: BrainstormLook["logs"]): BrainstormGraph
```

The graph of the brainstorm records alone, without the work they reached.

**`recordWavePoints`** · `packages/agent-factory/src/plan/plan-points.ts:259-270` · function · ×1 files · ×1 uses

```ts
export async function recordWavePoints(view: WaveView, events: readonly WaveEvent[]): Promise<PointsSummary>
```

Appends the wave's points to its plan's list, settles the points its done minors tasks were given and carries its
open minor points on; answers the counts after settling. For a wave with a plan only.

**`reportAgentFinding`** · `packages/agent-factory/src/plan/report-finding.ts:94-100` · function · ×1 files · ×1 uses

```ts
export async function reportAgentFinding(input: Record<string, unknown>, reporter: FindingReporter): Promise<string>
```

Stores the report of a factory agent in its repository's log; answers the text for the agent.

**`reportThreadFeedback`** · `packages/agent-factory/src/plan/report-finding.ts:73-85` · function · ×1 files · ×1 uses

```ts
export async function reportThreadFeedback(feedback: FeedbackParams, session: string, cwd: string): Promise<string>
```

Stores a call of the old tool `feedback` of the engine thread `session`; answers the text for the agent.

**`reportThreadFinding`** · `packages/agent-factory/src/plan/report-finding.ts:67-70` · function · ×1 files · ×1 uses

```ts
export async function reportThreadFinding(input: Record<string, unknown>, session: string, cwd: string): Promise<string>
```

Stores the report of the engine thread `session`; answers the text for the agent.

**`requireSpecificationEditable`** · `packages/agent-factory/src/plan/plan-approval.ts:226-246` · function · ×1 files · ×1 uses

```ts
export async function requireSpecificationEditable(brainstorm: Brainstorm, id: string, changes: Record<string, unknown> | undefined): Promise<void>
```

Throws `refused` when `changes` may not be written to the specification `id`:
- They set its links (`after`) although its plan landed; before that, links alone are taken whatever stage its wave is in
- Its wave takes no new goal any more (reviewing, merging, merged), or they move it to another plan although it has a
  wave: `applyGraph` alone holds the locks that move one with an unstarted wave. A cancelled wave refuses nothing

**`sessionsOf`** · `packages/agent-factory/src/plan/brainstorm.ts:91-93` · function · ×1 files · ×2 uses

```ts
export function sessionsOf(values: Record<string, unknown> | undefined): string[]
```

The sessions a record's values name; none for a record older than the field.

**`startDuePlans`** · `packages/agent-factory/src/plan/plan-due.ts:57-59` · function · ×1 files · ×1 uses

```ts
export async function startDuePlans(brainstormRepo: string, context: DueContext): Promise<DuePlans>
```

Starts every due plan of `brainstormRepo`'s brainstorm in the current release, each as its own session; none without a brainstorm.

**`startPlanner`** · `packages/agent-factory/src/plan/planner.ts:201-219` · function · ×1 files · ×1 uses

```ts
export async function startPlanner({ repo, plans: named, request, origin }: PlannerRequest, env: RunnerEnv = process.env): Promise<PlannerRun>
```

Starts a planner run in the background; `busy` while one runs in the repository.

**`stopPlan`** · `packages/agent-factory/src/plan/plan-approval.ts:643-669` · function · ×1 files · ×1 uses

```ts
export async function stopPlan(brainstorm: Brainstorm, planId: string, env: RunnerEnv | undefined): Promise<{ cancelled: string[] }>
```

Stops the started plan `planId`: its open waves are cancelled and it is an unapproved plan again (`plans.stop`).
- Merged waves and every branch stay; the next approval goes on from them, with new waves for the other goals
- A plan that landed before and was reopened stays landed: only its open waves are cancelled
- Refused while the plan has not started or has landed, `busy` while it is landing

**`supervisorIn`** · `packages/agent-factory/src/plan/message-kinds.ts:28` · re-export · ×1 files · ×1 uses

Defined in [`packages/agent-factory/src/plan/plan-supervisors.ts`](plan/plan-supervisors.ts.md#interface-supervisorIn)

**`supervisorIn`** · `packages/agent-factory/src/plan/plan-supervisors.ts:91-101` · function · ×1 files · ×1 uses

```ts
export async function supervisorIn(pool: string): Promise<string | null>
```

The session that supervises in the private pool `pool` now, null when nobody does. Rejects when it cannot be found out.

**`syncedPlans`** · `packages/agent-factory/src/plan/sync-facts.ts:27-33` · constant · ×1 files · ×1 uses

```ts
export const syncedPlans
```

The hooks of the plans, found through the waves that name them.

**`taskWork`** · `packages/agent-factory/src/plan/report-finding.ts:126` · constant · ×1 files · ×1 uses

```ts
export const taskWork
```

**`threadFindingCategories`** · `packages/agent-factory/src/plan/report-finding.ts:62-64` · function · ×1 files · ×1 uses

```ts
export async function threadFindingCategories(session: string): Promise<FindingCategories>
```

The categories the thread `session` was launched with.

**`wavesOfPlan`** · `packages/agent-factory/src/plan/plan-store.ts:264-266` · function · ×1 files · ×1 uses

```ts
export async function wavesOfPlan(plan: PlanState): Promise<WaveFile[]>
```

The waves of the plan, oldest first.

**`withLinksChanged`** · `packages/agent-factory/src/plan/link-changes.ts:45-58` · function · ×1 files · ×1 uses

```ts
export async function withLinksChanged<Answer>(brainstorm: Brainstorm, context: LinkContext, write: () => Promise<Answer>): Promise<{ answer: Answer; notes: string[] }>
```

Runs `write`, one write of the brainstorm, then `linksChanged` for the goals whose links or plan it changed, also when
it throws after writing. `notes`: what the writer has to know of the links it removed.

**`withPlanRecordsLock`** · `packages/agent-factory/src/plan/brainstorm.ts:431-433` · function · ×1 files · ×1 uses

```ts
export function withPlanRecordsLock<T>(repo: string, run: () => Promise<T>, signal?: AbortSignal): Promise<T>
```

Runs `run` while no other process starts a plan of `repo`'s brainstorm, writes a plan's approval or name, or gives one
of its goals a wave or the start of one.
- Not reentrant; never waited for while holding a wave's log lock
- An aborted `signal` ends the wait with `busy`
