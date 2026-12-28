# `packages/agent-factory/src/wave`

Runs waves: groups of coding tasks that share one central branch and are planned, built, reviewed and landed together.

Related tasks are judged as a whole here and reach the target branch as one merge commit. A supervisor or an approved plan declares a wave with ready tasks, with a goal that an orchestrator, the agent that writes the tasks and steers their coders, breaks down, or with both. The wave's tasks merge into its central branch, a long-lived branch below the target that is forked, kept up with the target and with its upstreams (the waves whose result it needs, also of other plans), landed and removed. The area also holds the contracts (agreed facts the coders work by), the process that runs a gate proof (a run of a branch tip's merge checks that shows whether it is a sound base) and the promotion of the factory's own release.

Declaring a wave forks its central branch, writes its event log and pokes it, which starts one detached runner process per wave (`wave-runner.ts`) or wakes the live one. The runner reads the state folded from that log, looks up the upstreams once per look (`wave-links.ts`: from the links of the goals the wave serves, or from the waves its record names) and runs the step its stage asks for: wait until they are built, that is their tasks are merged into their central branches, or merged when in another repository (`wave-queue.ts`); let the orchestrator of a wave with a goal plan, and once the gate proof of its base passed where it has one, merge the branches of those in its repository into its own and start tasks (`wave-build.ts`); then wait until the upstreams have merged, bring the target in, review where a final review is due, test and land (`wave-review.ts`). A base whose proof failed already blocks a starting or retried wave at once. Before landing, a wave's orchestrator is asked for its changelog entry and a summary for the user, which the merge notice brings to the supervisor; a failure there never holds back the landing. A final review after an approved one judges only what the wave changed since. A review is given the rejecting findings still open with their answers and settles each. On one a coder rejected and the reviewer keeps open, the orchestrator of a plan's wave with a goal rules before the verdict is acted on (`finding-rulings.ts`); a review whose rejecting findings are all waived counts as an approval. For a wave in review, scouts also update the map pages its change made stale (`wave-map-update.ts`). An upstream that was cancelled or deleted ends nothing: the wave keeps its work and waits, and its supervisor is told once. A conflict with the target or an upstream becomes a repair task (`wave-fixes.ts`), beside which no other task starts; a rejected final review sends the wave back to building with a repair task until the limit for such tasks is reached. A building wave of which nothing runs or can start and nobody was asked stands still (`wave-tasks.ts` decides it): its orchestrator, if it has one, gets one turn that is told why, after which the runner records the cause and rests. A conflict in a protected file, and most other failures, block it until a retry, added tasks or a changed goal, and a wave blocked by its checks is also retried once a target branch it descends from passes a gate proof. Progress lives in the log, so a new runner repeats the step a dead one left unfinished. When a wave ends, its agent runs and figures are saved in the log for its statistics. The runner's look at a merged or cancelled wave of a plan runs the plan's next step, which lands a finished plan; cancelling such a wave (`wave-cancel.ts`) therefore pokes its runner once more. What the owner, a supervisor or the orchestrator says to a coder with `tasks.message` is stored in that coder's message pool, for lone tasks too (`coder-delivery.ts`). Cancelling a task, of a wave or not, stores the request on disk, stops the task's runner and records the end itself (`wave-task-steps.ts`); a request whose caller died is completed by the task's runner as it ends or by the next look of the wave's runner.

## Boundaries

- The plan, stats, Pi and actions areas lie above this one, except the readers of brainstorm and plan records: the runner entry calls the rest and hands their functions to the stage modules, which must not import them
- Other areas change a wave's log through its locked append and poke the wave when its runner has to act; target syncs go without that lock into a file of their own beside the log; launching a wave's pending tasks is left to its runner, which holds the wave's lock
- The shared runner state in wave-process.ts is for modules inside the runner process; imported elsewhere it is a separate, unrelated state
- contracts.ts is loaded by the task runner, so it imports only Bun, node: and plain plugin modules

## Where to change

- Add a wave event or stage, or change how state follows from the log (raise the fold version too): `packages/agent-factory/src/wave/wave-record.ts`, `packages/agent-factory/src/wave/wave-store.ts`
- Change what a wave waits for, when it may start after others and how their code reaches it: `packages/agent-factory/src/wave/wave-links.ts`, `packages/agent-factory/src/wave/wave-queue.ts`, `packages/agent-factory/src/wave/wave-sync.ts`
- Change when the orchestrator is woken, what it is told or what it may rule on: `packages/agent-factory/src/wave/orchestrator.ts`, `packages/agent-factory/src/wave/wave-build.ts`, `packages/agent-factory/src/wave/wave-record.ts`
- Change when a task may start and which commit it starts from: `packages/agent-factory/src/wave/wave-proof-gate.ts`, `packages/agent-factory/src/wave/wave-task-start.ts`, `packages/agent-factory/src/wave/wave-tasks.ts`
- Change what reviewers see, when a review is skipped or what a rejection or a disputed finding leads to: `packages/agent-factory/src/wave/finding-rulings.ts`, `packages/agent-factory/src/wave/review-each.ts`, `packages/agent-factory/src/wave/wave-fixes.ts`, `packages/agent-factory/src/wave/wave-review.ts`
- Show clients a new field of a wave, or change its allowed actions or when it needs attention: `packages/agent-factory/src/wave/wave-record.ts`, `packages/agent-factory/src/wave/wave-views.ts`

## Parent

- [`packages/agent-factory/src/`](../src.md)

## Contents

| Name                                                                     | Description |
| ------------------------------------------------------------------------ | --- |
| [`coder-delivery.ts`](wave/coder-delivery.ts.md)                         | Puts what is said to a coder into its message pool and gets the coder's task to take it up. |
| [`coder-seat.ts`](wave/coder-seat.ts.md)                                 | Where a task's coder sits in the message pools: its pool, its address and its partner's (contract coder-build). |
| [`contracts.ts`](wave/contracts.ts.md)                                   | Reads and changes the contracts a wave's tasks work by, and tells the affected coders and orchestrators of each change. |
| [`finding-rulings.ts`](wave/finding-rulings.ts.md)                       | What the rulings of a wave's orchestrator on disputed findings make of the wave's reviews: which findings it still has… |
| [`gates-prove-runner.ts`](wave/gates-prove-runner.ts.md)                 | The background process that runs one gate proof, a check of a branch's tip, and wakes whoever waits for its result. |
| [`in-process-agents-test-kit.ts`](wave/in-process-agents-test-kit.ts.md) | Test helper that plays the factory's read-only agents as threads on a stand-in engine in the test process. |
| [`older-coders.ts`](wave/older-coders.ts.md)                             | The switch to the message pools for coders whose runner is of a release that fetches no pool message (contract… |
| [`older-messages.ts`](wave/older-messages.ts.md)                         | The switch to the message pools for a wave whose live runner is of a release without them (contract pools-build, "Older… |
| [`orchestration-closing.ts`](wave/orchestration-closing.ts.md)           | Checks the closing an orchestrator hands over after a turn and stores its decisions. |
| [`orchestrator-session.ts`](wave/orchestrator-session.ts.md)             | Reads back a wave orchestrator's session: its turns, tool calls, usage, current work and answers to coders' questions. |
| [`orchestrator.ts`](wave/orchestrator.ts.md)                             | Runs the turns of a wave's orchestrator, the agent that turns the wave's goal into tasks and steers its coders. |
| [`release-promotion.ts`](wave/release-promotion.ts.md)                   | Shows how far the running factory release lags behind master and promotes master to the new release in the background. |
| [`review-each.ts`](wave/review-each.ts.md)                               | Runs a wave's code reviews, per task and of the whole wave at the end, and hands each verdict to its task. |
| [`review-preview.ts`](wave/review-preview.ts.md)                         | Starts a running preview of the app around a wave's final review so the reviewer can check the UI in a browser. |
| [`role-figures.ts`](wave/role-figures.ts.md)                             | Computes per agent role how a wave went: lines changed, review time, tasks cut, review findings, tokens per report. |
| [`scout-caller.ts`](wave/scout-caller.ts.md)                             | Finds out on whose behalf a scout (a read-only exploring agent) is started: a wave, a plan, a task or a plain session. |
| [`stand-in-runners-test-kit.ts`](wave/stand-in-runners-test-kit.ts.md)   | Test helper that replaces the factory's background wave and task processes with cheap shell loops that do no work. |
| [`wave-build.ts`](wave/wave-build.ts.md)                                 | Drives a running wave while its tasks are written and built: starts tasks, runs reviews and orchestrator turns. |
| [`wave-cancel.ts`](wave/wave-cancel.ts.md)                               | Cancels a wave and cleans up after it: its scouts, its tasks, and a branch a conflict fix had moved |
| [`wave-declare.ts`](wave/wave-declare.ts.md)                             | Creates a new wave of coding tasks with its branch, and adds or replaces tasks in an existing one |
| [`wave-fixes.ts`](wave/wave-fixes.ts.md)                                 | Builds the repair tasks the factory adds by itself: for merge conflicts and for the final reviewer's findings |
| [`wave-kept.ts`](wave/wave-kept.ts.md)                                   | Saves a finished wave's agent runs, task facts and result table in its log, so later views need not recompute them |
| [`wave-links.ts`](wave/wave-links.ts.md)                                 | Looks up which waves a wave or plan waits for and which wait for it, and how far each of them is. |
| [`wave-map-update.ts`](wave/wave-map-update.ts.md)                       | Sends scouts to bring the repository map up to date with what a wave under review changed. |
| [`wave-message.ts`](wave/wave-message.ts.md)                             | Delivers what the owner or a supervisor says to a wave's orchestrator, answering its open question if it has one |
| [`wave-process.ts`](wave/wave-process.ts.md)                             | Shared state and tools of the wave runner process: stop signal, stage changes, review worktree, background jobs |
| [`wave-proof-gate.ts`](wave/wave-proof-gate.ts.md)                       | Holds back a wave's tasks until the checks passed on the commit they start from, and re-runs failed checks |
| [`wave-questions.ts`](wave/wave-questions.ts.md)                         | Tells which questions of a wave's orchestrator and of its coders are open, and which messages wake the orchestrator |
| [`wave-queue.ts`](wave/wave-queue.ts.md)                                 | Handles what a wave waits for and builds on: when it leaves the queue, whose commits it takes in, who is told |
| [`wave-record.ts`](wave/wave-record.ts.md)                               | Defines a wave's event log and how its current state is computed from it, with the rules of each stage. |
| [`wave-remove.ts`](wave/wave-remove.ts.md)                               | Deletes waves: one with its tasks on request, or never-started ones silently while their goals are being changed |
| [`wave-retry.ts`](wave/wave-retry.ts.md)                                 | Restarts a blocked or interrupted wave at the right stage, by request or once its target branch passes checks again |
| [`wave-review.ts`](wave/wave-review.ts.md)                               | Takes a built wave through its final checks and review and lands it on the target branch as one merge commit. |
| [`wave-runner.ts`](wave/wave-runner.ts.md)                               | The background process that drives one wave, stage by stage, until nothing is left to do or someone must decide. |
| [`wave-store.ts`](wave/wave-store.ts.md)                                 | Stores waves on disk: each wave's event log and state, the index of recent waves, and the poke that wakes its runner. |
| [`wave-sync.ts`](wave/wave-sync.ts.md)                                   | What waves hand in for the syncs of their central branches (`central-worktree/sync.ts`; contracts target-sync and… |
| [`wave-table.ts`](wave/wave-table.ts.md)                                 | Computes a wave's statistics table: tokens, time and cost of every agent, sums per role, and how the work flowed. |
| [`wave-task-start.ts`](wave/wave-task-start.ts.md)                       | Launches the tasks of a wave that are ready to start, on the right base commit, and records each start. |
| [`wave-task-steps.ts`](wave/wave-task-steps.ts.md)                       | Finds a task by name and carries out the checked actions on it: start, message, retry, cancel and remove. |
| [`wave-tasks.ts`](wave/wave-tasks.ts.md)                                 | Decides which tasks of a wave may start or are finished, whether the wave stands still, and validates added tasks. |
| [`wave-test-kit.ts`](wave/wave-test-kit.ts.md)                           | Shared fixture for the wave tests: real git repositories, ready-made waves and task sessions. |
| [`wave-update.ts`](wave/wave-update.ts.md)                               | Changes a declared wave or its tasks and answers what a task's run takes from its wave. |
| [`wave-views.ts`](wave/wave-views.ts.md)                                 | Builds what clients see of a wave: its stage, tasks, agents, cost, allowed actions and whether it needs attention. |
| [`wave-wait.ts`](wave/wave-wait.ts.md)                                   | Lets a supervisor wait until chosen tasks, waves, gate proofs or workspaces are finished or need attention. |

## Entry points

- [`packages/agent-factory/src/wave/release-promotion.ts`](wave/release-promotion.ts.md) — Background process that runs one promotion of the factory release
- [`packages/agent-factory/src/wave/wave-runner.ts`](wave/wave-runner.ts.md) — The wave runner process: `bun wave-runner.ts <wave id>`, spawned detached by a poke of the wave

## Imports from

- [`packages/agent-factory/src/`](../src.md)
- [`packages/agent-factory/src/actions/`](actions.md)
- [`packages/agent-factory/src/agents/`](agents.md)
- [`packages/agent-factory/src/base/`](base.md)
- [`packages/agent-factory/src/central-worktree/`](central-worktree.md)
- [`packages/agent-factory/src/plan/`](plan.md)
- [`packages/agent-factory/src/pool/`](pool.md)
- [`packages/agent-factory/src/stats/`](stats.md)
- [`packages/agent-factory/src/task/`](task.md)
- [`packages/agent-factory/src/views/`](views.md)
- [`packages/agent-factory/src/wave-graph/`](wave-graph.md)

## Imported by

- [`factory/`](../../../factory.md)
- [`packages/agent-factory/scripts/`](../scripts.md)
- [`packages/agent-factory/src/actions/`](actions.md)
- [`packages/agent-factory/src/central-worktree/`](central-worktree.md)
- [`packages/agent-factory/src/notify/`](notify.md)
- [`packages/agent-factory/src/pi/`](pi.md)
- [`packages/agent-factory/src/plan/`](plan.md)
- [`packages/agent-factory/src/scenarios/`](scenarios.md)
- [`packages/agent-factory/src/stats/`](stats.md)
- [`packages/agent-factory/src/task/`](task.md)
- [`packages/agent-factory/src/views/`](views.md)
- [`packages/agent-factory/src/workspace/`](workspace.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`waveFinal`](wave/wave-record.ts.md#interface-waveFinal) | constant | ×24 | ×46 |  | `packages/agent-factory/src/wave/wave-record.ts:78` |
| [`listWaves`](wave/wave-store.ts.md#interface-listWaves) | function | ×21 | ×30 | The waves `filter` chooses (`WaveFilter`), oldest first; waves declared in the same millisecond by id (stable, not… | `packages/agent-factory/src/wave/wave-store.ts:336-338` |
| [`WaveFile`](wave/wave-record.ts.md#interface-WaveFile) | interface | ×18 | ×50 |  | `packages/agent-factory/src/wave/wave-record.ts:286-288` |
| [`WaveFold`](wave/wave-record.ts.md#interface-WaveFold) | interface | ×16 | ×36 | Everything of a `WaveView` that needs no task state, and the last stage event's `detail`. | `packages/agent-factory/src/wave/wave-record.ts:317-373` |
| [`planNameOf`](wave/wave-store.ts.md#interface-planNameOf) | function | ×15 | ×23 | The plan name of a store `&lt;repo dir>/&lt;plan name>`. | `packages/agent-factory/src/wave/wave-store.ts:413-415` |
| [`readWave`](wave/wave-store.ts.md#interface-readWave) | function | ×14 | ×17 | The wave's file. A missing wave is a `not_found` `FactoryError`; one whose log cannot be folded an `UnreadableWave`. | `packages/agent-factory/src/wave/wave-store.ts:319-322` |
| [`lookWave`](wave/wave-views.ts.md#interface-lookWave) | function | ×9 | ×13 | The wave `id` as clients see it: its fold, its tasks' states and usage, whether its runner lives, its agents and runs.… | `packages/agent-factory/src/wave/wave-views.ts:194-264` |
| [`noteToSupervisor`](wave/wave-store.ts.md#interface-noteToSupervisor) | function | ×8 | ×15 | A word to the supervisor, the reviewer's `notify_supervisor` when `by` is absent: one `note` event, which `notify.ts`… | `packages/agent-factory/src/wave/wave-store.ts:625-627` |
| [`WaveLook`](wave/wave-views.ts.md#interface-WaveLook) | type | ×6 | ×15 | A wave's view and the log it was folded from (a notice keys on it), its agents, when it left the queue and when it… | `packages/agent-factory/src/wave/wave-views.ts:136` |
| [`findWave`](wave/wave-store.ts.md#interface-findWave) | function | ×6 | ×10 | The wave `name` names: its id or a unique prefix of it, else its tag (the newest wave carrying it that is not… | `packages/agent-factory/src/wave/wave-store.ts:608-617` |
| [`pokeWave`](wave/wave-store.ts.md#interface-pokeWave) | function | ×6 | ×8 | Makes the wave's runner look at the wave: the marker, then a new runner with `env` (default `process.env`) unless a… | `packages/agent-factory/src/wave/wave-store.ts:95-97` |
| [`EndedFold`](wave/wave-record.ts.md#interface-EndedFold) | type | ×5 | ×13 | An ended wave's fold with its kept record. | `packages/agent-factory/src/wave/wave-record.ts:390` |
| [`FoldedWave`](wave/wave-record.ts.md#interface-FoldedWave) | interface | ×5 | ×26 | A wave as its kept fold tells it, its events not read. | `packages/agent-factory/src/wave/wave-record.ts:281-284` |
| [`WaveEvent`](wave/wave-record.ts.md#interface-WaveEvent) | type | ×5 | ×19 | One line after the declaration. | `packages/agent-factory/src/wave/wave-record.ts:135-223` |
| [`WaveUpstream`](wave/wave-links.ts.md#interface-WaveUpstream) | type | ×4 | ×11 |  | `packages/agent-factory/src/wave/wave-links.ts:31` |
| [`appendWaveEvents`](wave/wave-store.ts.md#interface-appendWaveEvents) | function | ×4 | ×4 | Appends events to an existing wave in one write under its log's lock. `events` may be a function of the wave's fold… | `packages/agent-factory/src/wave/wave-store.ts:279-294` |
| [`coderSeat`](wave/coder-seat.ts.md#interface-coderSeat) | function | ×4 | ×5 | Of a started task, lone or of a wave; null: its wave was removed. | `packages/agent-factory/src/wave/coder-seat.ts:31-38` |
| [`declareWave`](wave/wave-declare.ts.md#interface-declareWave) | function | ×4 | ×4 | Declares a wave (`waves.start`) and pokes its runner; answers its view. | `packages/agent-factory/src/wave/wave-declare.ts:150-242` |
| [`listReadableWaves`](wave/wave-store.ts.md#interface-listReadableWaves) | function | ×4 | ×7 | `listWaves` for views: the waves that can be read, and the others by name. | `packages/agent-factory/src/wave/wave-store.ts:352-355` |
| [`UnreadableWave`](wave/wave-store.ts.md#interface-UnreadableWave) | class | ×3 | ×6 | A wave whose log this release cannot fold. | `packages/agent-factory/src/wave/wave-store.ts:168-175` |
| [`createWave`](wave/wave-store.ts.md#interface-createWave) | function | ×3 | ×4 | Makes a new wave's home with its log holding its declaration and its index entry, then links it from `wavesDir()`.… | `packages/agent-factory/src/wave/wave-store.ts:251-262` |
| [`liveWaveRunners`](wave/wave-store.ts.md#interface-liveWaveRunners) | function | ×3 | ×4 | The wave's live runner: the holder of its lock (`lockRunner`), named by the wave id; as a list. | `packages/agent-factory/src/wave/wave-store.ts:139-142` |
| [`planUpstreams`](wave/wave-links.ts.md#interface-planUpstreams) | function | ×3 | ×3 | The upstreams of every goal the plan has in the repository of its store, each goal's own and one entry per upstream. | `packages/agent-factory/src/wave/wave-links.ts:199-209` |
| [`waveUpstreams`](wave/wave-links.ts.md#interface-waveUpstreams) | function | ×3 | ×4 | The upstreams of the wave, in stored order. `waves`: the waves a view read already; a missing one is read. | `packages/agent-factory/src/wave/wave-links.ts:184-191` |
| [`ContractChange`](wave/contracts.ts.md#interface-ContractChange) | type | ×2 | ×3 | One changed part of a contract: a whole fact or document, or the lines of it that differ. | `packages/agent-factory/src/wave/contracts.ts:237-246` |
| [`FoldedTask`](wave/wave-record.ts.md#interface-FoldedTask) | type | ×2 | ×2 | A wave's task as the log knows it: `started` and `sessionId` set by the `task` event that started it. `dropped`: never… | `packages/agent-factory/src/wave/wave-record.ts:294-314` |
| [`JudgedReview`](wave/wave-record.ts.md#interface-JudgedReview) | type | ×2 | ×7 | A review as the fold holds it. `findings`: all open after it, those carried over from the review before included.… | `packages/agent-factory/src/wave/wave-record.ts:104` |
| [`MessageSender`](wave/wave-task-steps.ts.md#interface-MessageSender) | type | ×2 | ×2 | Who calls `tasks.message`: the orchestrator through its `factory` tool, the owner or a supervisor through any other… | `packages/agent-factory/src/wave/wave-task-steps.ts:275` |
| [`NewWaveEvent`](wave/wave-record.ts.md#interface-NewWaveEvent) | type | ×2 | ×7 | An event to append; `at` defaults to now. | `packages/agent-factory/src/wave/wave-record.ts:278` |
| [`RecentWaves`](wave/wave-sync.ts.md#interface-RecentWaves) | type | ×2 | ×2 | The recent waves of a repository, read once per sync run. | `packages/agent-factory/src/wave/wave-sync.ts:29` |
| [`WaveFinalReview`](wave/wave-record.ts.md#interface-WaveFinalReview) | type | ×2 | ×4 | One final review of the wave. `contracts`: the hash of the contracts it was given under, without the wave's own… | `packages/agent-factory/src/wave/wave-record.ts:119` |
| [`WaveTaskReview`](wave/wave-record.ts.md#interface-WaveTaskReview) | type | ×2 | ×4 | One review of a task of a wave (`review-each.ts`): `key`/`taskId` the task, `round` the task's round judged, `tree` the… | `packages/agent-factory/src/wave/wave-record.ts:113` |
| [`awaitsWaveRuling`](wave/wave-record.ts.md#interface-awaitsWaveRuling) | function | ×2 | ×2 | Whether an orchestrated wave still awaits its orchestrator's ruling on the wave: its rejection, or its own suites… | `packages/agent-factory/src/wave/wave-record.ts:261-269` |
| [`byStarted`](wave/wave-views.ts.md#interface-byStarted) | function | ×2 | ×2 |  | `packages/agent-factory/src/wave/wave-views.ts:164-166` |
| [`cancelWave`](wave/wave-cancel.ts.md#interface-cancelWave) | function | ×2 | ×2 |  | `packages/agent-factory/src/wave/wave-cancel.ts:23-44` |
| [`contractCheck`](wave/contracts.ts.md#interface-contractCheck) | function | ×2 | ×2 | The task runner's look before a coder turn of the task `taskId`: the follow-ups left on its record and one per contract… | `packages/agent-factory/src/wave/contracts.ts:400-431` |
| [`contractKind`](wave/contracts.ts.md#interface-contractKind) | function | ×2 | ×2 | Whether the contract `name` is a directory of facts, one document, or does not exist (null). | `packages/agent-factory/src/wave/contracts.ts:119-122` |
| [`contractNames`](wave/contracts.ts.md#interface-contractNames) | function | ×2 | ×2 | The names of every contract of `store`. | `packages/agent-factory/src/wave/contracts.ts:113-116` |
| [`declaration`](wave/wave-test-kit.ts.md#interface-declaration) | function | ×2 | ×3 |  | `packages/agent-factory/src/wave/wave-test-kit.ts:280-296` |
| [`findTaskOrPending`](wave/wave-task-steps.ts.md#interface-findTaskOrPending) | function | ×2 | ×4 | The task whose id is `id` or starts with it: its record, else the first such pending task of the waves. | `packages/agent-factory/src/wave/wave-task-steps.ts:50-62` |
| [`isOrchestratorQuestionOpenAt`](wave/wave-questions.ts.md#interface-isOrchestratorQuestionOpenAt) | function | ×2 | ×2 | Whether the own question at `index` of `events` is open. | `packages/agent-factory/src/wave/wave-questions.ts:42-46` |
| [`isPending`](wave/wave-task-steps.ts.md#interface-isPending) | constant | ×2 | ×4 |  | `packages/agent-factory/src/wave/wave-task-steps.ts:64` |
| [`isWavesAddCall`](wave/orchestrator-session.ts.md#interface-isWavesAddCall) | constant | ×2 | ×2 | An orchestrator's `factory` call adding tasks to its wave (`waves.add`). | `packages/agent-factory/src/wave/orchestrator-session.ts:45` |
| [`noteUndelivered`](wave/wave-update.ts.md#interface-noteUndelivered) | function | ×2 | ×2 | A message accepted for the wave's task `taskId` that reached its coder's host once it was done: told to the supervisor,… | `packages/agent-factory/src/wave/wave-update.ts:335-344` |
| [`orchestratorHome`](wave/orchestrator-session.ts.md#interface-orchestratorHome) | function | ×2 | ×2 | The session directory (brief, turn lock) and the session id of the orchestrator of wave `waveId`, beside the wave's… | `packages/agent-factory/src/wave/orchestrator-session.ts:38-40` |
| [`orchestratorHome`](wave/orchestrator-session.ts.md#interface-orchestratorHome) | re-export | ×2 | ×2 | from packages/agent-factory/src/wave/orchestrator-session.ts | `packages/agent-factory/src/wave/orchestrator.ts:111` |
| [`readContract`](wave/contracts.ts.md#interface-readContract) | function | ×2 | ×2 | The facts of the contract `name` (path -> text); an empty map when it does not exist, an error when it cannot be read. | `packages/agent-factory/src/wave/contracts.ts:149-170` |
| [`retitleTask`](wave/wave-update.ts.md#interface-retitleTask) | function | ×2 | ×2 | Sets the title of the task `taskId`: its record and, for a wave's task, the wave's `update` event. | `packages/agent-factory/src/wave/wave-update.ts:68-80` |
| [`scoutAgentRow`](wave/wave-views.ts.md#interface-scoutAgentRow) | function | ×2 | ×3 |  | `packages/agent-factory/src/wave/wave-views.ts:364-370` |
| [`sessionWaveFolds`](wave/wave-store.ts.md#interface-sessionWaveFolds) | function | ×2 | ×2 | The folds of the linked waves the session `origin` declared. For views, as `listReadableWaves`: `unreadable` names its… | `packages/agent-factory/src/wave/wave-store.ts:453-460` |
| [`startLoneTask`](wave/wave-task-steps.ts.md#interface-startLoneTask) | function | ×2 | ×2 | A task outside a wave launched on `target`, by default the branch checked out in `cwd` (`tasks.start`), once its models… | `packages/agent-factory/src/wave/wave-task-steps.ts:357-371` |
| [`startsTasks`](wave/wave-tasks.ts.md#interface-startsTasks) | constant | ×2 | ×2 | Whether the wave starts its tasks now: building, or orchestrating (the orchestrator's tasks start while it writes the… | `packages/agent-factory/src/wave/wave-tasks.ts:44` |
| [`storeDependencies`](wave/wave-store.ts.md#interface-storeDependencies) | function | ×2 | ×2 | The plan store's dependencies: those of its most recently declared wave that has any; [] when none has. | `packages/agent-factory/src/wave/wave-store.ts:424-428` |
| [`taskRunWave`](wave/wave-update.ts.md#interface-taskRunWave) | function | ×2 | ×3 | The wave of the task `record` (null: none) and why the task's merge must not land now (`mergeRefusal`, null when it… | `packages/agent-factory/src/wave/wave-update.ts:44-65` |
| [`taskView`](wave/wave-views.ts.md#interface-taskView) | function | ×2 | ×6 |  | `packages/agent-factory/src/wave/wave-views.ts:52-54` |
| [`taskWave`](wave/wave-views.ts.md#interface-taskWave) | function | ×2 | ×3 | What the task's view reads of its wave (`TaskWave`): null outside one, `removed` when its wave is gone. `known`: the… | `packages/agent-factory/src/wave/wave-views.ts:40-50` |
| [`updateWave`](wave/wave-update.ts.md#interface-updateWave) | function | ×2 | ×2 | `waves.update`: the change checked and appended under the log lock as one `update` event. | `packages/agent-factory/src/wave/wave-update.ts:267-309` |
| [`waveCentralBranchName`](wave/wave-declare.ts.md#interface-waveCentralBranchName) | function | ×2 | ×2 | The name of the central branch of a wave `tag` on `target`: `&lt;target>-&lt;tag with "/" as "-">`. | `packages/agent-factory/src/wave/wave-declare.ts:46-48` |
| [`waveCoderSeat`](wave/coder-seat.ts.md#interface-waveCoderSeat) | function | ×2 | ×4 | Of a task of `fold`, started or not. | `packages/agent-factory/src/wave/coder-seat.ts:22-28` |
| [`waveContractName`](wave/contracts.ts.md#interface-waveContractName) | function | ×2 | ×2 | The contract of the wave's own decisions and file ownership: `wave-` + its tag in the contract alphabet. | `packages/agent-factory/src/wave/contracts.ts:569-571` |
| [`AppliedContract`](wave/contracts.ts.md#interface-AppliedContract) | type | ×1 | ×1 | What `contracts.apply` answers: the changed parts, the fact an op added or edited or the document's new version, and… | `packages/agent-factory/src/wave/contracts.ts:436-447` |
| [`CONTRACT_DIR`](wave/contracts.ts.md#interface-CONTRACT_DIR) | constant | ×1 | ×1 |  | `packages/agent-factory/src/wave/contracts.ts:38` |
| [`CoderSeat`](wave/coder-seat.ts.md#interface-CoderSeat) | interface | ×1 | ×4 |  | `packages/agent-factory/src/wave/coder-seat.ts:14-19` |
| [`OrchestrationClosing`](wave/orchestrator.ts.md#interface-OrchestrationClosing) | type | ×1 | ×1 | The orchestrator's closing of a wave, restated in full by every `orchestration_done`; its decisions stand in the wave's… | `packages/agent-factory/src/wave/orchestrator.ts:117-127` |
| [`OwnerNote`](wave/wave-record.ts.md#interface-OwnerNote) | type | ×1 | ×1 | An entry of a wave's closing that the owner sees, uses or must decide. | `packages/agent-factory/src/wave/wave-record.ts:132` |
| [`OwnerNoteSection`](wave/wave-record.ts.md#interface-OwnerNoteSection) | type | ×1 | ×3 | The owner-notes section an orchestrator's entry marked `owner` goes to: owner_changes, deviations, limits, follow_ups… | `packages/agent-factory/src/wave/wave-record.ts:130` |
| [`ProtectedConflictError`](wave/wave-fixes.ts.md#interface-ProtectedConflictError) | class | ×1 | ×1 | A conflict no agent may resolve: the conflicting `files` are protected. The message says what to do by hand. | `packages/agent-factory/src/wave/wave-fixes.ts:29-33` |
| [`RECENT_WAVES_MS`](wave/wave-store.ts.md#interface-RECENT_WAVES_MS) | constant | ×1 | ×1 | How long a final wave, from its last write, stays in the default listing and in its repository's index. | `packages/agent-factory/src/wave/wave-store.ts:159` |
| [`RetryPlanSteps`](wave/wave-retry.ts.md#interface-RetryPlanSteps) | type | ×1 | ×1 | The plan steps of a retry. | `packages/agent-factory/src/wave/wave-retry.ts:38-42` |
| [`RunPlace`](wave/wave-views.ts.md#interface-RunPlace) | type | ×1 | ×2 | Where a run belongs (contract wave-metrics-specification-39/runs). | `packages/agent-factory/src/wave/wave-views.ts:157` |
| [`WatchedWorkspaces`](wave/wave-wait.ts.md#interface-WatchedWorkspaces) | type | ×1 | ×1 | The workspaces (exact ids) a `tasks.wait` watches, the reader of their current view and the folder of their records… | `packages/agent-factory/src/wave/wave-wait.ts:57` |
| [`WaveConflict`](wave/wave-record.ts.md#interface-WaveConflict) | type | ×1 | ×1 | Bringing the target or a source (`from`) in conflicted: the task `key` resolves it, whose worktree holds the wave's… | `packages/agent-factory/src/wave/wave-record.ts:127` |
| [`WaveOrchestrator`](wave/orchestrator-session.ts.md#interface-WaveOrchestrator) | type | ×1 | ×1 | A wave's orchestrator session as read once per look: its turns, its summary, its running turn's subject, the questions… | `packages/agent-factory/src/wave/orchestrator-session.ts:205` |
| [`WavePlanSteps`](wave/wave-declare.ts.md#interface-WavePlanSteps) | type | ×1 | ×2 | The plan steps of declaring or updating a wave (`WAVE_PLAN_STEPS` in `plan-store.ts`), run where its checks reach them. | `packages/agent-factory/src/wave/wave-declare.ts:133-147` |
| [`WaveTaskEntry`](wave/wave-record.ts.md#interface-WaveTaskEntry) | type | ×1 | ×1 | A task spec as the `tasks` event stores it, its body (`TaskBody`) flat on it. `key` unique in the wave,… | `packages/agent-factory/src/wave/wave-record.ts:35` |
| [`addWaveTasks`](wave/wave-declare.ts.md#interface-addWaveTasks) | function | ×1 | ×1 | Adds `tasks` (`waves.add`'s, unchecked specs) to the wave `waveId` names and pokes its runner; answers its view. | `packages/agent-factory/src/wave/wave-declare.ts:245-291` |
| [`agentRow`](wave/wave-views.ts.md#interface-agentRow) | function | ×1 | ×1 | The one row builder of every agent, its run (`AgentRun`, contract `metrics`) included: `handle` (`&lt;type>:&lt;id>`, the… | `packages/agent-factory/src/wave/wave-views.ts:147-151` |
| [`applyContract`](wave/contracts.ts.md#interface-applyContract) | function | ×1 | ×1 | `contracts.apply`: one memory-store op on one fact of the contract `name` of the store `plan`, under the contracts… | `packages/agent-factory/src/wave/contracts.ts:528-546` |
| [`applyWaveEvent`](wave/wave-record.ts.md#interface-applyWaveEvent) | function | ×1 | ×1 | Applies one event to `fold` in place. | `packages/agent-factory/src/wave/wave-record.ts:449-584` |
| [`approvedAt`](wave/finding-rulings.ts.md#interface-approvedAt) | function | ×1 | ×1 | When `review` became an approval: as it was given, or by the ruling that waived all that rejected; null: it is none. | `packages/agent-factory/src/wave/finding-rulings.ts:28-34` |
| [`awaitsRuling`](wave/wave-record.ts.md#interface-awaitsRuling) | function | ×1 | ×1 | Whether the orchestrator of an orchestrated wave rules on the block of task `key` (null: the rejection) since `since`. | `packages/agent-factory/src/wave/wave-record.ts:237-240` |
| [`cancelCheckedTask`](wave/wave-task-steps.ts.md#interface-cancelCheckedTask) | function | ×1 | ×1 | `tasks.cancel` of a started task: its refusal, else cancelled. | `packages/agent-factory/src/wave/wave-task-steps.ts:320-323` |
| [`cancelPendingWaveTask`](wave/wave-task-steps.ts.md#interface-cancelPendingWaveTask) | function | ×1 | ×1 | Drops a wave's pending task in one compare-and-append: a `tasks` event with it `dropped`, and an `update` per task… | `packages/agent-factory/src/wave/wave-task-steps.ts:86-105` |
| [`checkOrchestrationDone`](wave/orchestration-closing.ts.md#interface-checkOrchestrationDone) | constant | ×1 | ×1 | `checkOrchestration` for a hand-over: the wave and its plan are the thread's values. | `packages/agent-factory/src/wave/orchestration-closing.ts:104-106` |
| [`checkRuleOnFindings`](wave/finding-rulings.ts.md#interface-checkRuleOnFindings) | constant | ×1 | ×1 | Refuses rulings that do not name each disputed finding the turn gave exactly once. | `packages/agent-factory/src/wave/finding-rulings.ts:84-88` |
| [`coderRow`](wave/wave-views.ts.md#interface-coderRow) | function | ×1 | ×1 | A started task's agent (coder or documenter), named by its key: its own usage and its time in state `running`. | `packages/agent-factory/src/wave/wave-views.ts:358-362` |
| [`commit`](wave/wave-test-kit.ts.md#interface-commit) | function | ×1 | ×2 |  | `packages/agent-factory/src/wave/wave-test-kit.ts:60-65` |
| [`completeRequestedCancel`](wave/wave-task-steps.ts.md#interface-completeRequestedCancel) | function | ×1 | ×1 | Completes the cancel asked for the task `id`, if one is; the caller holds the task lock and no other runner lives. | `packages/agent-factory/src/wave/wave-task-steps.ts:207-209` |
| [`computeWaveTable`](wave/wave-table.ts.md#interface-computeWaveTable) | function | ×1 | ×1 | The table of the wave as `look` shows it, computed now. | `packages/agent-factory/src/wave/wave-table.ts:54-84` |
| [`configConflictText`](wave/wave-fixes.ts.md#interface-configConflictText) | function | ×1 | ×1 | What a fix task's request says about a `factory.yaml` in conflict: the version its worktree holds (`kept`) and where… | `packages/agent-factory/src/wave/wave-fixes.ts:42-50` |
| [`contractsByStability`](wave/contracts.ts.md#interface-contractsByStability) | function | ×1 | ×1 | The plan's contracts by name, then the wave contracts by name: a wave's own contract changes during the wave, and name… | `packages/agent-factory/src/wave/contracts.ts:190-196` |
| [`decisionEntries`](wave/orchestration-closing.ts.md#interface-decisionEntries) | function | ×1 | ×1 | `tool`'s decisions; throws for none or naming the first incomplete one. | `packages/agent-factory/src/wave/orchestration-closing.ts:48-52` |
| [`decisionsOfFact`](wave/contracts.ts.md#interface-decisionsOfFact) | function | ×1 | ×1 | The decision texts of a `decisions` fact, without their keys and reasons. | `packages/agent-factory/src/wave/contracts.ts:86-88` |
| [`deliverToCoderPost`](wave/coder-delivery.ts.md#interface-deliverToCoderPost) | function | ×1 | ×2 | Has the task of the coder at `address` take what waits there. A task without a record gets it at its start. A handover… | `packages/agent-factory/src/wave/coder-delivery.ts:98-112` |
| [`findTask`](wave/wave-task-steps.ts.md#interface-findTask) | function | ×1 | ×5 | The task whose id is `id` or starts with it; a wave's pending task is refused. | `packages/agent-factory/src/wave/wave-task-steps.ts:67-71` |
| [`goalsGoneFromPlan`](wave/wave-queue.ts.md#interface-goalsGoneFromPlan) | function | ×1 | ×1 | The goals the wave serves that are no longer in its plan. | `packages/agent-factory/src/wave/wave-queue.ts:112-118` |
| [`handOverToOlderRunner`](wave/older-messages.ts.md#interface-handOverToOlderRunner) | function | ×1 | ×2 | Hands the messages waiting for the wave's orchestrator to a live runner of an older release; answers whether it did:… | `packages/agent-factory/src/wave/older-messages.ts:30-44` |
| [`initialFold`](wave/wave-record.ts.md#interface-initialFold) | function | ×1 | ×1 | A declared wave's state: `building` (`orchestrating` with a goal), `queued` with `after` or `isQueued`. | `packages/agent-factory/src/wave/wave-record.ts:398-405` |
| [`isApproved`](wave/finding-rulings.ts.md#interface-isApproved) | constant | ×1 | ×1 | Whether `review` counts as an approval, the one rule for every step that asks for one. | `packages/agent-factory/src/wave/finding-rulings.ts:37` |
| [`isGateProofWaitDetail`](wave/wave-record.ts.md#interface-isGateProofWaitDetail) | constant | ×1 | ×1 |  | `packages/agent-factory/src/wave/wave-record.ts:231` |
| [`isOpenTask`](wave/wave-tasks.ts.md#interface-isOpenTask) | function | ×1 | ×1 | Whether the task may still change files: neither `done` nor `cancelled`. | `packages/agent-factory/src/wave/wave-tasks.ts:32-35` |
| [`isRoundsBlock`](wave/wave-record.ts.md#interface-isRoundsBlock) | function | ×1 | ×1 | A wave task's block its orchestrator rules on: its rounds used up (`max_rounds: &lt;gates or review>`) or stopped at the… | `packages/agent-factory/src/wave/wave-record.ts:272-274` |
| [`isWaveMerge`](wave/wave-proof-gate.ts.md#interface-isWaveMerge) | function | ×1 | ×1 | Whether a wave's merge, however old, produced `commit`: its gates ran on that tree, so the commit is green without a… | `packages/agent-factory/src/wave/wave-proof-gate.ts:22-24` |
| [`isWorkspaceRunning`](wave/wave-wait.ts.md#interface-isWorkspaceRunning) | constant | ×1 | ×1 |  | `packages/agent-factory/src/wave/wave-wait.ts:65` |
| [`keptOf`](wave/wave-kept.ts.md#interface-keptOf) | function | ×1 | ×1 | The kept record of a final wave from its look: its runs and its tasks' facts, exactly what the look computed, and its… | `packages/agent-factory/src/wave/wave-kept.ts:19-24` |
| [`listWavesByStore`](wave/wave-store.ts.md#interface-listWavesByStore) | function | ×1 | ×1 | The waves `listWaves({ plan: store })` answers for each of `stores`, without their events, by store, from one listing… | `packages/agent-factory/src/wave/wave-store.ts:341-345` |
| [`listedTasks`](wave/wave-views.ts.md#interface-listedTasks) | function | ×1 | ×2 | The listed views of `records`, each wave read once however many of its tasks are listed; one of `readWaves`, which the… | `packages/agent-factory/src/wave/wave-views.ts:57-66` |
| [`loneCoderSeat`](wave/coder-seat.ts.md#interface-loneCoderSeat) | function | ×1 | ×1 |  | `packages/agent-factory/src/wave/coder-seat.ts:40-43` |
| [`messageOrchestrator`](wave/wave-message.ts.md#interface-messageOrchestrator) | function | ×1 | ×1 | `origin`: the calling session. `question`: the text of the question the message answered, null when none was open. | `packages/agent-factory/src/wave/wave-message.ts:20-40` |
| [`messageTask`](wave/wave-task-steps.ts.md#interface-messageTask) | function | ×1 | ×2 | `tasks.message`: the checks, then the text said to the coder, then its wave poked. `speaker` absent: the factory's own… | `packages/agent-factory/src/wave/wave-task-steps.ts:284-289` |
| [`milestoneEnded`](wave/wave-record.ts.md#interface-milestoneEnded) | function | ×1 | ×1 | Whether a milestone with its waves at `stages` has ended: every one final and one merged (a milestone with nothing… | `packages/agent-factory/src/wave/wave-record.ts:90-92` |
| [`namedTaskId`](wave/wave-task-steps.ts.md#interface-namedTaskId) | function | ×1 | ×8 | The id of the task `name` names, exactly one way; a name its wave lacks is `not_found`. | `packages/agent-factory/src/wave/wave-task-steps.ts:123-129` |
| [`namedUpstreams`](wave/wave-links.ts.md#interface-namedUpstreams) | function | ×1 | ×3 | `waveUpstreams` without their states, which run git to judge. | `packages/agent-factory/src/wave/wave-links.ts:194-196` |
| [`noteIgnoredKeys`](wave/wave-update.ts.md#interface-noteIgnoredKeys) | function | ×1 | ×1 | Tells the supervisor `text`, the keys of `factory.yaml` a process of the wave ignores, unless its log holds that note;… | `packages/agent-factory/src/wave/wave-update.ts:325-329` |
| [`onlyAdds`](wave/contracts.ts.md#interface-onlyAdds) | function | ×1 | ×1 | Whether every change only adds text (a change whose old text is not known is no addition). | `packages/agent-factory/src/wave/contracts.ts:330-332` |
| [`openOrchestratorQuestion`](wave/wave-questions.ts.md#interface-openOrchestratorQuestion) | function | ×1 | ×1 | The newest open own question; null: none. | `packages/agent-factory/src/wave/wave-questions.ts:56-61` |
| [`openOrchestratorQuestionIndex`](wave/wave-questions.ts.md#interface-openOrchestratorQuestionIndex) | function | ×1 | ×1 | The index of the newest open own question; -1 when none. | `packages/agent-factory/src/wave/wave-questions.ts:51-53` |
| [`openWaveChains`](wave/wave-links.ts.md#interface-openWaveChains) | function | ×1 | ×3 | What the waves `waveIds` wait for and what waits for them, through whole chains of links, also of other plans. | `packages/agent-factory/src/wave/wave-links.ts:228-237` |
| [`orchestratorTurnAt`](wave/wave-record.ts.md#interface-orchestratorTurnAt) | function | ×1 | ×1 | The turn recorded by the wave's latest orchestrator launch at or before `at`; null: none, or one launched without a… | `packages/agent-factory/src/wave/wave-record.ts:616-620` |
| [`passedOnNoteIndex`](wave/wave-record.ts.md#interface-passedOnNoteIndex) | function | ×1 | ×1 | The index of the last note that left the question `task` waits on since its state entry to the supervisor; -1 while… | `packages/agent-factory/src/wave/wave-record.ts:641-644` |
| [`planConflict`](wave/wave-fixes.ts.md#interface-planConflict) | function | ×1 | ×1 | The conflict of a plan's central branch, as it is now, with the commit `onto` of its target. | `packages/agent-factory/src/wave/wave-fixes.ts:101-111` |
| [`pokeWaveRunner`](wave/wave-store.ts.md#interface-pokeWaveRunner) | function | ×1 | ×1 | Pokes the wave's runner and waits until a new one looked at the wave; one that cannot start or ends before that is… | `packages/agent-factory/src/wave/wave-store.ts:117-124` |
| [`proofGate`](wave/wave-proof-gate.ts.md#interface-proofGate) | function | ×1 | ×1 | Whether the wave's tasks may start: its gate proof (none, passed or flaky) passed, still runs, or failed. | `packages/agent-factory/src/wave/wave-proof-gate.ts:27-36` |
| [`proveAndWake`](wave/gates-prove-runner.ts.md#interface-proveAndWake) | function | ×1 | ×1 | Runs the proof `id` until a signal stops it, then wakes whom its end concerns; a signal that comes after the end stops… | `packages/agent-factory/src/wave/gates-prove-runner.ts:19-30` |
| [`publishedReview`](wave/wave-views.ts.md#interface-publishedReview) | function | ×1 | ×1 | A wave's or its task's review as published: without what only its later steps read. | `packages/agent-factory/src/wave/wave-views.ts:69-71` |
| [`queueMessage`](wave/wave-task-steps.ts.md#interface-queueMessage) | function | ×1 | ×1 | `tasks.message` to a wave's pending task: said into its coder's pool, where it waits until the task starts. | `packages/agent-factory/src/wave/wave-task-steps.ts:299-311` |
| [`recordOrchestratorAnswer`](wave/wave-questions.ts.md#interface-recordOrchestratorAnswer) | function | ×1 | ×3 | Answered or returned. null: the open question without an id. | `packages/agent-factory/src/wave/wave-questions.ts:121-137` |
| [`recordOrchestratorQuestion`](wave/wave-questions.ts.md#interface-recordOrchestratorQuestion) | function | ×1 | ×1 |  | `packages/agent-factory/src/wave/wave-questions.ts:105-113` |
| [`releaseStatus`](wave/release-promotion.ts.md#interface-releaseStatus) | function | ×1 | ×1 | The current release against master's head of the factory's repository `repo`. | `packages/agent-factory/src/wave/release-promotion.ts:89-113` |
| [`removeTask`](wave/wave-task-steps.ts.md#interface-removeTask) | function | ×1 | ×1 | `tasks.remove`: its branch and record deleted under the task lock, then its open wave poked, whose runner may rest… | `packages/agent-factory/src/wave/wave-task-steps.ts:334-351` |
| [`removeWaveWithTasks`](wave/wave-remove.ts.md#interface-removeWaveWithTasks) | function | ×1 | ×1 |  | `packages/agent-factory/src/wave/wave-remove.ts:46-87` |
| [`retryTask`](wave/wave-task-steps.ts.md#interface-retryTask) | function | ×1 | ×1 | `tasks.retry` but its message: the checked retry, then its wave poked. | `packages/agent-factory/src/wave/wave-task-steps.ts:314-317` |
| [`retryWave`](wave/wave-retry.ts.md#interface-retryWave) | function | ×1 | ×1 | Retries the wave `waveId` names; `provesRedAgain`: a tip of its target known red is proven again, as someone asked for… | `packages/agent-factory/src/wave/wave-retry.ts:60-111` |
| [`sayToStartedCoder`](wave/coder-delivery.ts.md#interface-sayToStartedCoder) | function | ×1 | ×1 | Says `text` to the coder of a started task, the answer to the question it waits with if any; its pool has it then. | `packages/agent-factory/src/wave/coder-delivery.ts:54-59` |
| [`scoutCallerOf`](wave/scout-caller.ts.md#interface-scoutCallerOf) | function | ×1 | ×1 | The caller of a scout started in `dir` (a real path), the store of its plan and the overrides of the wave whose models… | `packages/agent-factory/src/wave/scout-caller.ts:37-48` |
| [`sessionPart`](wave/wave-views.ts.md#interface-sessionPart) | constant | ×1 | ×1 | What a row takes from a session file it has: its own calls, a session without a call has zero usage. | `packages/agent-factory/src/wave/wave-views.ts:154` |
| [`speakerOf`](wave/wave-task-steps.ts.md#interface-speakerOf) | function | ×1 | ×2 | Who speaks in a call by `sender`: without a calling session (`origin`) that is no orchestrator's, the owner. | `packages/agent-factory/src/wave/wave-task-steps.ts:278-281` |
| [`standstillOf`](wave/wave-tasks.ts.md#interface-standstillOf) | function | ×1 | ×1 | Whether the wave stands still, and why: it builds, nothing of it runs or can start, and nobody was asked. `views`: its… | `packages/agent-factory/src/wave/wave-tasks.ts:184-214` |
| [`startPromotion`](wave/release-promotion.ts.md#interface-startPromotion) | function | ×1 | ×1 | `release.promote`: starts the promotion of master's head of `repo`; answers it running. | `packages/agent-factory/src/wave/release-promotion.ts:125-138` |
| [`stopWaveRunners`](wave/wave-store.ts.md#interface-stopWaveRunners) | function | ×1 | ×1 | Ends the wave's runners (SIGTERM: the runner cancels its commands and lets the lock go). | `packages/agent-factory/src/wave/wave-store.ts:145-147` |
| [`syncedWaves`](wave/wave-sync.ts.md#interface-syncedWaves) | constant | ×1 | ×1 | The hooks of the waves for one sync run; `records` words what their orchestrators read of merged commits. | `packages/agent-factory/src/wave/wave-sync.ts:34-52` |
| [`tagPrefix`](wave/wave-record.ts.md#interface-tagPrefix) | function | ×1 | ×1 | A milestone's tag prefix: the tag up to and including its last `/`; a one-segment tag: "". | `packages/agent-factory/src/wave/wave-record.ts:85-87` |
| [`turnsTime`](wave/orchestrator-session.ts.md#interface-turnsTime) | function | ×1 | ×1 |  | `packages/agent-factory/src/wave/orchestrator-session.ts:224-226` |
| [`untoldContractChanges`](wave/wave-record.ts.md#interface-untoldContractChanges) | function | ×1 | ×1 | The contract changes no turn of the wave's orchestrator was told yet; never its own writes. | `packages/agent-factory/src/wave/wave-record.ts:647-653` |
| [`untoldMessages`](wave/wave-record.ts.md#interface-untoldMessages) | function | ×1 | ×1 | The supervisor's messages no turn of the orchestrator was told yet, each with the orchestrator's question it answers… | `packages/agent-factory/src/wave/wave-record.ts:623-635` |
| [`updateTask`](wave/wave-update.ts.md#interface-updateTask) | function | ×1 | ×1 | `tasks.update`: a pending task's change appended as one `update` event, a started task's body sent to its coder and… | `packages/agent-factory/src/wave/wave-update.ts:128-191` |
| [`validateTaskSpecs`](wave/wave-tasks.ts.md#interface-validateTaskSpecs) | function | ×1 | ×1 | Checks task specs a wave adds against the keys it has: an object each, unique key of `[A-Za-z0-9._-]+`, non-empty… | `packages/agent-factory/src/wave/wave-tasks.ts:240-267` |
| [`waitForTasks`](wave/wave-wait.ts.md#interface-waitForTasks) | function | ×1 | ×1 | Waits until all watched tasks and waves rest, one needs attention, the deadline passes or nothing is watched.… | `packages/agent-factory/src/wave/wave-wait.ts:71-93` |
| [`watchedIds`](wave/wave-wait.ts.md#interface-watchedIds) | function | ×1 | ×1 | The tasks and gate proofs `ids` name (an id no task has may be a proof's). | `packages/agent-factory/src/wave/wave-wait.ts:207-219` |
| [`watchedNothing`](wave/wave-wait.ts.md#interface-watchedNothing) | constant | ×1 | ×1 | What a wait of workspaces alone watches. | `packages/agent-factory/src/wave/wave-wait.ts:63` |
| [`watchedTag`](wave/wave-wait.ts.md#interface-watchedTag) | function | ×1 | ×1 | The tasks and waves under `tag`. | `packages/agent-factory/src/wave/wave-wait.ts:233-246` |
| [`watchedWave`](wave/wave-wait.ts.md#interface-watchedWave) | function | ×1 | ×1 | The wave `waveId` and its started tasks. | `packages/agent-factory/src/wave/wave-wait.ts:222-230` |
| [`waveCentral`](wave/wave-record.ts.md#interface-waveCentral) | constant | ×1 | ×1 | The wave's central branch as the shared code of `central-worktree/` takes it. | `packages/agent-factory/src/wave/wave-record.ts:376` |
| [`waveClosed`](wave/wave-record.ts.md#interface-waveClosed) | constant | ×1 | ×1 |  | `packages/agent-factory/src/wave/wave-record.ts:80` |
| [`waveDir`](wave/wave-store.ts.md#interface-waveDir) | function | ×1 | ×1 | The wave's entry in `wavesDir()`: a link to its home. | `packages/agent-factory/src/wave/wave-store.ts:62-64` |
| [`waveLanding`](wave/wave-record.ts.md#interface-waveLanding) | function | ×1 | ×1 | The changelog entry of a merged or merging wave: its orchestrator's text, else what its closing says the owner can do… | `packages/agent-factory/src/wave/wave-record.ts:590-597` |
| [`waveLockPath`](base/home.ts.md#interface-waveLockPath) | re-export | ×1 | ×1 | from packages/agent-factory/src/base/home.ts | `packages/agent-factory/src/wave/wave-store.ts:52` |
| [`waveMerges`](wave/wave-store.ts.md#interface-waveMerges) | function | ×1 | ×1 | The merges of `repo`'s linked waves, however old; reads only the waves not known as ended. One that cannot be read is… | `packages/agent-factory/src/wave/wave-store.ts:466-471` |
| [`waveNeedsAttention`](wave/wave-views.ts.md#interface-waveNeedsAttention) | function | ×1 | ×1 | It waits for the supervisor (invariant 8): resting `blocked` or interrupted, or stuck (whether or not its runner has… | `packages/agent-factory/src/wave/wave-views.ts:124-126` |
| [`wavePath`](base/home.ts.md#interface-wavePath) | re-export | ×1 | ×1 | from packages/agent-factory/src/base/home.ts | `packages/agent-factory/src/wave/wave-store.ts:52` |
| [`wavePokePath`](wave/wave-store.ts.md#interface-wavePokePath) | function | ×1 | ×1 | The poke marker: present while a poke has not been looked at yet. | `packages/agent-factory/src/wave/wave-store.ts:77-79` |
| [`waveReviewsDir`](wave/wave-store.ts.md#interface-waveReviewsDir) | function | ×1 | ×2 | The reviewer's sessions and patch files of the wave. | `packages/agent-factory/src/wave/wave-store.ts:82-84` |
| [`waveSlotDependencies`](wave/wave-store.ts.md#interface-waveSlotDependencies) | function | ×1 | ×1 | The `.deps` links of a wave's pi-slots: its declaration's dependencies as shared checkouts of its plan; undefined… | `packages/agent-factory/src/wave/wave-store.ts:418-421` |
| [`waveTable`](wave/wave-table.ts.md#interface-waveTable) | function | ×1 | ×1 | The wave `waveId`'s table: its kept one once final, else computed now. | `packages/agent-factory/src/wave/wave-table.ts:36-39` |
| [`waveTaskViews`](wave/wave-views.ts.md#interface-waveTaskViews) | function | ×1 | ×1 | The looks of the wave's started tasks by key (`taskLook`), with their views and wall time by state as maps of their… | `packages/agent-factory/src/wave/wave-views.ts:81-104` |
| [`waveTasksMerged`](wave/wave-record.ts.md#interface-waveTasksMerged) | constant | ×1 | ×1 | A wave past building: its tasks are all merged into its central branch and no message or handoff wakes its orchestrator. | `packages/agent-factory/src/wave/wave-record.ts:82` |
| [`wavesDir`](base/home.ts.md#interface-wavesDir) | re-export | ×1 | ×1 | from packages/agent-factory/src/base/home.ts | `packages/agent-factory/src/wave/wave-store.ts:52` |
| [`withUnstartedWaves`](wave/wave-remove.ts.md#interface-withUnstartedWaves) | function | ×1 | ×1 | Runs `act` while none of the waves `ids` can start: their runners are stopped and their locks held. | `packages/agent-factory/src/wave/wave-remove.ts:111-128` |
| [`writePlanContract`](wave/contracts.ts.md#interface-writePlanContract) | function | ×1 | ×1 | The architect's `contract_write`: `contracts.apply` on the plan's contract `name`, created if new; no wave lists it. | `packages/agent-factory/src/wave/contracts.ts:582-584` |
| [`writeWaveContract`](wave/contracts.ts.md#interface-writeWaveContract) | function | ×1 | ×1 | The orchestrator's `contract_write`: `contracts.apply` on the plan's contract `name`, created if new; the wave lists it… | `packages/agent-factory/src/wave/contracts.ts:574-579` |

**`waveFinal`** · `packages/agent-factory/src/wave/wave-record.ts:78` · constant · ×24 files · ×46 uses

```ts
export const waveFinal
```

**`listWaves`** · `packages/agent-factory/src/wave/wave-store.ts:336-338` · function · ×21 files · ×30 uses

```ts
export async function listWaves(filter: WaveFilter = {}): Promise<WaveFile[]>
```

The waves `filter` chooses (`WaveFilter`), oldest first; waves declared in the same millisecond by id (stable, not
their declaration order), never in the varying order the directories are read in. A wave whose link dangles is left out;
one that cannot be read throws `UnreadableWave`: a caller that decides what is free or gone never misses it.

**`WaveFile`** · `packages/agent-factory/src/wave/wave-record.ts:286-288` · interface · ×18 files · ×50 uses

```ts
export interface WaveFile extends FoldedWave
```

**`WaveFold`** · `packages/agent-factory/src/wave/wave-record.ts:317-373` · interface · ×16 files · ×36 uses

```ts
export interface WaveFold extends WaveDeclaration
```

Everything of a `WaveView` that needs no task state, and the last stage event's `detail`.

**`planNameOf`** · `packages/agent-factory/src/wave/wave-store.ts:413-415` · function · ×15 files · ×23 uses

```ts
export function planNameOf(store: string): string
```

The plan name of a store `<repo dir>/<plan name>`.

**`readWave`** · `packages/agent-factory/src/wave/wave-store.ts:319-322` · function · ×14 files · ×17 uses

```ts
export async function readWave(id: string): Promise<WaveFile>
```

The wave's file. A missing wave is a `not_found` `FactoryError`; one whose log cannot be folded an `UnreadableWave`.

**`lookWave`** · `packages/agent-factory/src/wave/wave-views.ts:194-264` · function · ×9 files · ×13 uses

```ts
export async function lookWave(id: string, known?: readonly FoldedWave[]): Promise<WaveLook>
```

The wave `id` as clients see it: its fold, its tasks' states and usage, whether its runner lives, its agents and
runs. `known`: waves read already, every open one among them (else the open ones are read). Final ones are not needed:
they neither wait for this wave nor block its removal, and `waveUpstreams` reads each wave it misses there.

**`noteToSupervisor`** · `packages/agent-factory/src/wave/wave-store.ts:625-627` · function · ×8 files · ×15 uses

```ts
export async function noteToSupervisor(waveId: string, text: string, taskId: string | null, by?: "orchestrator" | "plan" | "plan_failed" | "retry" | "stranded", card?: FactoryCard, ask?: DecisionAsk): Promise<void>
```

A word to the supervisor, the reviewer's `notify_supervisor` when `by` is absent: one `note` event, which `notify.ts` turns into one notice to the wave's origin.

**`WaveLook`** · `packages/agent-factory/src/wave/wave-views.ts:136` · type · ×6 files · ×15 uses

```ts
export type WaveLook
```

A wave's view and the log it was folded from (a notice keys on it), its agents, when it left the queue and when it
reached its final stage. `orchestrator`: its session read once for the look, null before its first turn. `runs`: its
agents' runs and the unknown runs of tasks whose record is gone; `unknown`: the runs of unknown usage. `taskLooks`:
its started tasks' looks by key. `lastFacts`: the time of the last fact its records hold of each agent's run, by
handle (`waveLastFacts`); an agent without one is absent. `standstillKeys`: the tasks that hold a wave that stands
still, also while an orchestrator turn runs; empty when it does not.

**`findWave`** · `packages/agent-factory/src/wave/wave-store.ts:608-617` · function · ×6 files · ×10 uses

```ts
export async function findWave(name: string): Promise<WaveFile>
```

The wave `name` names: its id or a unique prefix of it, else its tag (the newest wave carrying it that is not
cancelled, as `after` resolves one). An id prefix wins over a tag: only a name no id starts with reads every wave.

**`pokeWave`** · `packages/agent-factory/src/wave/wave-store.ts:95-97` · function · ×6 files · ×8 uses

```ts
export async function pokeWave(id: string, env?: RunnerEnv): Promise<boolean>
```

Makes the wave's runner look at the wave: the marker, then a new runner with `env` (default `process.env`) unless a
live one holds the wave's lock. Resolves with true when it started a runner.

**`EndedFold`** · `packages/agent-factory/src/wave/wave-record.ts:390` · type · ×5 files · ×13 uses

```ts
export type EndedFold
```

An ended wave's fold with its kept record.

**`FoldedWave`** · `packages/agent-factory/src/wave/wave-record.ts:281-284` · interface · ×5 files · ×26 uses

```ts
export interface FoldedWave
```

A wave as its kept fold tells it, its events not read.

**`WaveEvent`** · `packages/agent-factory/src/wave/wave-record.ts:135-223` · type · ×5 files · ×19 uses

```ts
export type WaveEvent
```

One line after the declaration.

**`WaveUpstream`** · `packages/agent-factory/src/wave/wave-links.ts:31` · type · ×4 files · ×11 uses

```ts
export type WaveUpstream
```

**`appendWaveEvents`** · `packages/agent-factory/src/wave/wave-store.ts:279-294` · function · ×4 files · ×4 uses

```ts
export async function appendWaveEvents(id: string, events: NewWaveEvent[] | ChooseWaveEvents): Promise<WaveEvent[] | null>
```

Appends events to an existing wave in one write under its log's lock. `events` may be a function of the wave's fold
read under that lock (a compare-and-append): it returns the events, or null to append nothing; it may throw. It never
appends to the same wave nor reads it with `readWave`, which may take the lock it runs inside and wait for ever:
`readEvents` answers the wave's events under that lock. Returns the events as written, null when the function returned
null.

**`coderSeat`** · `packages/agent-factory/src/wave/coder-seat.ts:31-38` · function · ×4 files · ×5 uses

```ts
export async function coderSeat(record: Pick<TaskRecord, "id" | "wave">): Promise<CoderSeat | null>
```

Of a started task, lone or of a wave; null: its wave was removed.

**`declareWave`** · `packages/agent-factory/src/wave/wave-declare.ts:150-242` · function · ×4 files · ×4 uses

```ts
export async function declareWave(params: WaveInput, { cwd, env, origin }: DeclareContext, planSteps: WavePlanSteps)
```

Declares a wave (`waves.start`) and pokes its runner; answers its view.

**`listReadableWaves`** · `packages/agent-factory/src/wave/wave-store.ts:352-355` · function · ×4 files · ×7 uses

```ts
export async function listReadableWaves(filter: WaveFilter = {}): Promise<{ waves: WaveFile[]; unreadable: Unknown[] }>
```

`listWaves` for views: the waves that can be read, and the others by name.
- `unreadable` may name waves outside `filter`'s repo, tag or plan: what they are is not known
- Never decide from it that something is free or gone

**`UnreadableWave`** · `packages/agent-factory/src/wave/wave-store.ts:168-175` · class · ×3 files · ×6 uses

```ts
export class UnreadableWave extends Error
```

A wave whose log this release cannot fold.

**`createWave`** · `packages/agent-factory/src/wave/wave-store.ts:251-262` · function · ×3 files · ×4 uses

```ts
export async function createWave(declaration: WaveDeclaration): Promise<void>
```

Makes a new wave's home with its log holding its declaration and its index entry, then links it from `wavesDir()`. Throws when the wave exists.

**`liveWaveRunners`** · `packages/agent-factory/src/wave/wave-store.ts:139-142` · function · ×3 files · ×4 uses

```ts
export async function liveWaveRunners(id: string): Promise<number[]>
```

The wave's live runner: the holder of its lock (`lockRunner`), named by the wave id; as a list.

**`planUpstreams`** · `packages/agent-factory/src/wave/wave-links.ts:199-209` · function · ×3 files · ×3 uses

```ts
export async function planUpstreams(plan: PlanState): Promise<WaveUpstream[]>
```

The upstreams of every goal the plan has in the repository of its store, each goal's own and one entry per upstream.

**`waveUpstreams`** · `packages/agent-factory/src/wave/wave-links.ts:184-191` · function · ×3 files · ×4 uses

```ts
export async function waveUpstreams(fold: WaveFold, waves?: readonly FoldedWave[]): Promise<WaveUpstream[]>
```

The upstreams of the wave, in stored order. `waves`: the waves a view read already; a missing one is read.

**`ContractChange`** · `packages/agent-factory/src/wave/contracts.ts:237-246` · type · ×2 files · ×3 uses

```ts
export type ContractChange
```

One changed part of a contract: a whole fact or document, or the lines of it that differ.

**`FoldedTask`** · `packages/agent-factory/src/wave/wave-record.ts:294-314` · type · ×2 files · ×2 uses

```ts
export type FoldedTask
```

A wave's task as the log knows it: `started` and `sessionId` set by the `task` event that started it. `dropped`: never
started, and a later `tasks` event dropped it (it could never start, or `tasks.cancel` cancelled it pending); it counts as cancelled.

**`JudgedReview`** · `packages/agent-factory/src/wave/wave-record.ts:104` · type · ×2 files · ×7 uses

```ts
export type JudgedReview
```

A review as the fold holds it. `findings`: all open after it, those carried over from the review before included.
`answers`: how whoever fixes answered the earlier findings it was given; `earlier`: what the reviewer said of them.
Both absent when it was given none and in an event of an older release.
`ruled`: the wave's orchestrator had its turn on the review's disputed findings (`finding_ruling`), `at` its end.

**`MessageSender`** · `packages/agent-factory/src/wave/wave-task-steps.ts:275` · type · ×2 files · ×2 uses

```ts
export type MessageSender
```

Who calls `tasks.message`: the orchestrator through its `factory` tool, the owner or a supervisor through any other call.

**`NewWaveEvent`** · `packages/agent-factory/src/wave/wave-record.ts:278` · type · ×2 files · ×7 uses

```ts
export type NewWaveEvent
```

An event to append; `at` defaults to now.

**`RecentWaves`** · `packages/agent-factory/src/wave/wave-sync.ts:29` · type · ×2 files · ×2 uses

```ts
export type RecentWaves
```

The recent waves of a repository, read once per sync run.

**`WaveFinalReview`** · `packages/agent-factory/src/wave/wave-record.ts:119` · type · ×2 files · ×4 uses

```ts
export type WaveFinalReview
```

One final review of the wave. `contracts`: the hash of the contracts it was given under, without the wave's own
`decisions` (null: none; absent: recorded by an earlier release, unknown). `tree`: the git tree it judged; absent
without a reviewer run and in an event of an older release.

**`WaveTaskReview`** · `packages/agent-factory/src/wave/wave-record.ts:113` · type · ×2 files · ×4 uses

```ts
export type WaveTaskReview
```

One review of a task of a wave (`review-each.ts`): `key`/`taskId` the task, `round` the task's round
judged, `tree` the task worktree's tree it judged on `base` (the next review's diff starts there while the base stays),
`contracts` the hash of the contracts' text in its prompt (null: none), `change` the patch id of `tree` against
`base`: a later round with the same change takes an approval over unreviewed. `error`: why a failed run failed.

**`awaitsWaveRuling`** · `packages/agent-factory/src/wave/wave-record.ts:261-269` · function · ×2 files · ×2 uses

```ts
export function awaitsWaveRuling(stage: WaveStage, isOrchestrated: boolean, events: readonly WaveEvent[]): boolean
```

Whether an orchestrated wave still awaits its orchestrator's ruling on the wave: its rejection, or its own suites
failing (blocked `gates` right after a failed `gate` event). A failed gate proof blocks `building` with no `gate`
event before its stage event and stays the supervisor's, as does `infra`.

**`byStarted`** · `packages/agent-factory/src/wave/wave-views.ts:164-166` · function · ×2 files · ×2 uses

```ts
export function byStarted<Row extends AgentRow>(rows: Row[]): Row[]
```

**`cancelWave`** · `packages/agent-factory/src/wave/wave-cancel.ts:23-44` · function · ×2 files · ×2 uses

```ts
export async function cancelWave(waveId: string, env: RunnerEnv | undefined): Promise<{ wave: WaveView }>
```

**`contractCheck`** · `packages/agent-factory/src/wave/contracts.ts:400-431` · function · ×2 files · ×2 uses

```ts
export async function contractCheck(taskId: string): Promise<string | null>
```

The task runner's look before a coder turn of the task `taskId`: the follow-ups left on its record and
one per contract whose stamp differs from the store's now (the facts that differ, their old text not known). Stores
the new stamps and clears the notes. Null when nothing changed or the task has no contracts.

**`contractKind`** · `packages/agent-factory/src/wave/contracts.ts:119-122` · function · ×2 files · ×2 uses

```ts
export async function contractKind(store: string, name: string): Promise<"facts" | "document" | null>
```

Whether the contract `name` is a directory of facts, one document, or does not exist (null).

**`contractNames`** · `packages/agent-factory/src/wave/contracts.ts:113-116` · function · ×2 files · ×2 uses

```ts
export async function contractNames(store: string): Promise<string[]>
```

The names of every contract of `store`.

**`declaration`** · `packages/agent-factory/src/wave/wave-test-kit.ts:280-296` · function · ×2 files · ×3 uses

```ts
export function declaration(id: string, overrides: Partial<WaveDeclaration> = {}): WaveDeclaration
```

**`findTaskOrPending`** · `packages/agent-factory/src/wave/wave-task-steps.ts:50-62` · function · ×2 files · ×4 uses

```ts
export async function findTaskOrPending(id: string): Promise<TaskRecord | PendingWaveTask>
```

The task whose id is `id` or starts with it: its record, else the first such pending task of the waves.

**`isOrchestratorQuestionOpenAt`** · `packages/agent-factory/src/wave/wave-questions.ts:42-46` · function · ×2 files · ×2 uses

```ts
export function isOrchestratorQuestionOpenAt(events: readonly WaveEvent[], index: number): boolean
```

Whether the own question at `index` of `events` is open.

**`isPending`** · `packages/agent-factory/src/wave/wave-task-steps.ts:64` · constant · ×2 files · ×4 uses

```ts
export const isPending
```

**`isWavesAddCall`** · `packages/agent-factory/src/wave/orchestrator-session.ts:45` · constant · ×2 files · ×2 uses

```ts
export const isWavesAddCall
```

An orchestrator's `factory` call adding tasks to its wave (`waves.add`).

**`noteUndelivered`** · `packages/agent-factory/src/wave/wave-update.ts:335-344` · function · ×2 files · ×2 uses

```ts
export async function noteUndelivered(waveId: string, taskId: string, message: string): Promise<void>
```

A message accepted for the wave's task `taskId` that reached its coder's host once it was done: told to the supervisor,
so it is not lost. A removed wave has nobody left to tell.

**`orchestratorHome`** · `packages/agent-factory/src/wave/orchestrator-session.ts:38-40` · function · ×2 files · ×2 uses

```ts
export function orchestratorHome(waveId: string): { dir: string; sessionId: string }
```

The session directory (brief, turn lock) and the session id of the orchestrator of wave `waveId`, beside the wave's reviews; the id holds the wave, so `findSession` finds this wave's session.

**`orchestratorHome`** · `packages/agent-factory/src/wave/orchestrator.ts:111` · re-export · ×2 files · ×2 uses

Defined in [`packages/agent-factory/src/wave/orchestrator-session.ts`](wave/orchestrator-session.ts.md#interface-orchestratorHome)

**`readContract`** · `packages/agent-factory/src/wave/contracts.ts:149-170` · function · ×2 files · ×2 uses

```ts
export async function readContract(store: string, name: string, withIds = false): Promise<ContractFacts>
```

The facts of the contract `name` (path -> text); an empty map when it does not exist, an error when it cannot be read.

**`retitleTask`** · `packages/agent-factory/src/wave/wave-update.ts:68-80` · function · ×2 files · ×2 uses

```ts
export async function retitleTask(taskId: string, title: string): Promise<void>
```

Sets the title of the task `taskId`: its record and, for a wave's task, the wave's `update` event.

**`scoutAgentRow`** · `packages/agent-factory/src/wave/wave-views.ts:364-370` · function · ×2 files · ×3 uses

```ts
export function scoutAgentRow({ view, usage, context, firstTurn, sessionIds }: ScoutRead, place: RunPlace, tag: string | null): AgentRow
```

**`sessionWaveFolds`** · `packages/agent-factory/src/wave/wave-store.ts:453-460` · function · ×2 files · ×2 uses

```ts
export async function sessionWaveFolds(origin: string): Promise<{ folds: WaveFold[]; unreadable: Unknown[] }>
```

The folds of the linked waves the session `origin` declared. For views, as `listReadableWaves`: `unreadable` names its
waves that cannot be read, and those of unknown origin.

**`startLoneTask`** · `packages/agent-factory/src/wave/wave-task-steps.ts:357-371` · function · ×2 files · ×2 uses

```ts
export async function startLoneTask({
  cwd,
  target: givenTarget,
  ...input
}: Omit<LaunchInput, "target" | "beforeRecord"> & { overrides: StoredSettings; cwd: string | undefined; target?: string }): Promise<TaskView>
```

A task outside a wave launched on `target`, by default the branch checked out in `cwd` (`tasks.start`), once its
models are available; answers its view.

**`startsTasks`** · `packages/agent-factory/src/wave/wave-tasks.ts:44` · constant · ×2 files · ×2 uses

```ts
export const startsTasks
```

Whether the wave starts its tasks now: building, or orchestrating (the orchestrator's tasks start while it writes the next).

**`storeDependencies`** · `packages/agent-factory/src/wave/wave-store.ts:424-428` · function · ×2 files · ×2 uses

```ts
export async function storeDependencies(store: string): Promise<WaveDependency[]>
```

The plan store's dependencies: those of its most recently declared wave that has any; [] when none has.

**`taskRunWave`** · `packages/agent-factory/src/wave/wave-update.ts:44-65` · function · ×2 files · ×3 uses

```ts
export async function taskRunWave(record: TaskRecord): Promise<{ id: string; mergeRefusal: string | null; testFiles: string[]; key: string | null; plan: string | null; pointIds: string[]; rejectedFindingIds: string[] } | null>
```

The wave of the task `record` (null: none) and why the task's merge must not land now
(`mergeRefusal`, null when it may; invariant 2): a task of a wave whose review began (`reviewBegan`) would bring commits
onto the wave's central branch that its gates and reviewer never saw, or that are lost once it merged. The plugin asks right before a task merges, so
no path (an action, a `/factory` command typed into the session, a resume) gets past it. A task outside a wave
merges as before. `testFiles`: the test files the wave's task names now, read at every call so a `tasks.update`
holds for the next round. `key` (null when the wave lists no such task) and `plan` name the task's gate runs and merge
in the run facts. `pointIds`: the ids of the points a minors task was given, empty for any other task.
`rejectedFindingIds`: the ids of the rejecting findings of the wave's last judged final review, empty unless it rejected.

**`taskView`** · `packages/agent-factory/src/wave/wave-views.ts:52-54` · function · ×2 files · ×6 uses

```ts
export async function taskView(record: TaskRecord): Promise<TaskView>
```

**`taskWave`** · `packages/agent-factory/src/wave/wave-views.ts:40-50` · function · ×2 files · ×3 uses

```ts
export async function taskWave(record: TaskRecord, known?: WaveFold): Promise<TaskWave>
```

What the task's view reads of its wave (`TaskWave`): null outside one, `removed` when its wave is gone. `known`: the
fold the caller read already (`waveTaskViews`).

**`updateWave`** · `packages/agent-factory/src/wave/wave-update.ts:267-309` · function · ×2 files · ×2 uses

```ts
export async function updateWave(update: WaveUpdate, env: RunnerEnv | undefined, planSteps: Pick<WavePlanSteps, "withGoalsKept">): Promise<{ wave: WaveView; changed: boolean }>
```

`waves.update`: the change checked and appended under the log lock as one `update` event.

**`waveCentralBranchName`** · `packages/agent-factory/src/wave/wave-declare.ts:46-48` · function · ×2 files · ×2 uses

```ts
export function waveCentralBranchName(target: string, tag: string): string
```

The name of the central branch of a wave `tag` on `target`: `<target>-<tag with "/" as "-">`.

**`waveCoderSeat`** · `packages/agent-factory/src/wave/coder-seat.ts:22-28` · function · ×2 files · ×4 uses

```ts
export function waveCoderSeat(fold: WaveFold, key: string): CoderSeat
```

Of a task of `fold`, started or not.

**`waveContractName`** · `packages/agent-factory/src/wave/contracts.ts:569-571` · function · ×2 files · ×2 uses

```ts
export function waveContractName(tag: string): string
```

The contract of the wave's own decisions and file ownership: `wave-` + its tag in the contract alphabet.

**`AppliedContract`** · `packages/agent-factory/src/wave/contracts.ts:436-447` · type · ×1 files · ×1 uses

```ts
export type AppliedContract
```

What `contracts.apply` answers: the changed parts, the fact an op added or edited or the document's new version, and who was told.

**`CONTRACT_DIR`** · `packages/agent-factory/src/wave/contracts.ts:38` · constant · ×1 files · ×1 uses

```ts
export const CONTRACT_DIR
```

**`CoderSeat`** · `packages/agent-factory/src/wave/coder-seat.ts:14-19` · interface · ×1 files · ×4 uses

```ts
export interface CoderSeat
```

**`OrchestrationClosing`** · `packages/agent-factory/src/wave/orchestrator.ts:117-127` · type · ×1 files · ×1 uses

```ts
export type OrchestrationClosing
```

The orchestrator's closing of a wave, restated in full by every `orchestration_done`; its decisions stand in the wave's contract.

**`OwnerNote`** · `packages/agent-factory/src/wave/wave-record.ts:132` · type · ×1 files · ×1 uses

```ts
export type OwnerNote
```

An entry of a wave's closing that the owner sees, uses or must decide.

**`OwnerNoteSection`** · `packages/agent-factory/src/wave/wave-record.ts:130` · type · ×1 files · ×3 uses

```ts
export type OwnerNoteSection
```

The owner-notes section an orchestrator's entry marked `owner` goes to: owner_changes, deviations, limits, follow_ups in turn.

**`ProtectedConflictError`** · `packages/agent-factory/src/wave/wave-fixes.ts:29-33` · class · ×1 files · ×1 uses

```ts
export class ProtectedConflictError extends Error
```

A conflict no agent may resolve: the conflicting `files` are protected. The message says what to do by hand.

**`RECENT_WAVES_MS`** · `packages/agent-factory/src/wave/wave-store.ts:159` · constant · ×1 files · ×1 uses

```ts
export const RECENT_WAVES_MS
```

How long a final wave, from its last write, stays in the default listing and in its repository's index.

**`RetryPlanSteps`** · `packages/agent-factory/src/wave/wave-retry.ts:38-42` · type · ×1 files · ×1 uses

```ts
export type RetryPlanSteps
```

The plan steps of a retry.

**`RunPlace`** · `packages/agent-factory/src/wave/wave-views.ts:157` · type · ×1 files · ×2 uses

```ts
export type RunPlace
```

Where a run belongs (contract wave-metrics-specification-39/runs).

**`WatchedWorkspaces`** · `packages/agent-factory/src/wave/wave-wait.ts:57` · type · ×1 files · ×1 uses

```ts
export type WatchedWorkspaces
```

The workspaces (exact ids) a `tasks.wait` watches, the reader of their current view and the folder of their records `<id>.json`.

**`WaveConflict`** · `packages/agent-factory/src/wave/wave-record.ts:127` · type · ×1 files · ×1 uses

```ts
export type WaveConflict
```

Bringing the target or a source (`from`) in conflicted: the task `key` resolves it, whose worktree holds the wave's
central branch `head` with the commit `onto` merged in and the markers left (`wave-fixes.ts`). `files`: the conflicting
paths. Without `from` an earlier release wrote it: the target's tip, onto which its task's start moves the central branch.

**`WaveOrchestrator`** · `packages/agent-factory/src/wave/orchestrator-session.ts:205` · type · ×1 files · ×1 uses

```ts
export type WaveOrchestrator
```

A wave's orchestrator session as read once per look: its turns, its summary, its running turn's subject, the questions of
the wave's coders, its last recorded launch. Subjects come from the turns recorded by the wave's launches.

**`WavePlanSteps`** · `packages/agent-factory/src/wave/wave-declare.ts:133-147` · type · ×1 files · ×2 uses

```ts
export type WavePlanSteps
```

The plan steps of declaring or updating a wave (`WAVE_PLAN_STEPS` in `plan-store.ts`), run where its checks reach them.

**`WaveTaskEntry`** · `packages/agent-factory/src/wave/wave-record.ts:35` · type · ×1 files · ×1 uses

```ts
export type WaveTaskEntry
```

A task spec as the `tasks` event stores it, its body (`TaskBody`) flat on it. `key` unique in the wave,
`[A-Za-z0-9._-]+`; `after` = keys of the same wave; `model`: which tier this task's coder runs on, absent: the last
of the wave's `roles.coder`, resolved against the wave's stored settings when the task starts. `id`: the task's id,
given when it is declared and taken by its launch. `review`: the wave's reviewer judges this task before it merges;
absent: only the wave's final review sees its change.

**`addWaveTasks`** · `packages/agent-factory/src/wave/wave-declare.ts:245-291` · function · ×1 files · ×1 uses

```ts
export async function addWaveTasks(waveId: string, tasks: unknown[], env: RunnerEnv | undefined)
```

Adds `tasks` (`waves.add`'s, unchecked specs) to the wave `waveId` names and pokes its runner; answers its view.

**`agentRow`** · `packages/agent-factory/src/wave/wave-views.ts:147-151` · function · ×1 files · ×1 uses

```ts
export function agentRow(handle: string, caller: CallerPart, sessions: SessionPart): AgentRow
```

The one row builder of every agent, its run (`AgentRun`, contract `metrics`) included: `handle` (`<type>:<id>`, the
handle of its agent records) names it and its type; `cacheHit` from its usage.

**`applyContract`** · `packages/agent-factory/src/wave/contracts.ts:528-546` · function · ×1 files · ×1 uses

```ts
export async function applyContract(plan: string, name: string, op: unknown, author: { by?: string; orchestrator?: string }): Promise<AppliedContract>
```

`contracts.apply`: one memory-store op on one fact of the contract `name` of the store `plan`, under the contracts
lock; a contract the store lacks is created. The waves listing it are told (`reportContractChange`).

**`applyWaveEvent`** · `packages/agent-factory/src/wave/wave-record.ts:449-584` · function · ×1 files · ×1 uses

```ts
export function applyWaveEvent(fold: WaveFold, declaration: WaveDeclaration, event: WaveEvent): void
```

Applies one event to `fold` in place.

**`approvedAt`** · `packages/agent-factory/src/wave/finding-rulings.ts:28-34` · function · ×1 files · ×1 uses

```ts
export function approvedAt(review: RuledReview & { at: string }): string | null
```

When `review` became an approval: as it was given, or by the ruling that waived all that rejected; null: it is none.

**`awaitsRuling`** · `packages/agent-factory/src/wave/wave-record.ts:237-240` · function · ×1 files · ×1 uses

```ts
export function awaitsRuling(events: readonly WaveEvent[], key: string | null, since: string): boolean
```

Whether the orchestrator of an orchestrated wave rules on the block of task `key` (null: the rejection) since `since`.

**`cancelCheckedTask`** · `packages/agent-factory/src/wave/wave-task-steps.ts:320-323` · function · ×1 files · ×1 uses

```ts
export async function cancelCheckedTask(record: TaskRecord, env: RunnerEnv | undefined): Promise<void>
```

`tasks.cancel` of a started task: its refusal, else cancelled.

**`cancelPendingWaveTask`** · `packages/agent-factory/src/wave/wave-task-steps.ts:86-105` · function · ×1 files · ×1 uses

```ts
export async function cancelPendingWaveTask({ key, wave }: PendingWaveTask, env: RunnerEnv | undefined): Promise<PendingCancel>
```

Drops a wave's pending task in one compare-and-append: a `tasks` event with it `dropped`, and an `update` per task
whose `after` names it, with what it waited for in its place (`afterWithout`): none is stranded, and tasks sharing a
file keep their order. Then pokes the wave.

**`checkOrchestrationDone`** · `packages/agent-factory/src/wave/orchestration-closing.ts:104-106` · constant · ×1 files · ×1 uses

```ts
export const checkOrchestrationDone
```

`checkOrchestration` for a hand-over: the wave and its plan are the thread's values.

**`checkRuleOnFindings`** · `packages/agent-factory/src/wave/finding-rulings.ts:84-88` · constant · ×1 files · ×1 uses

```ts
export const checkRuleOnFindings
```

Refuses rulings that do not name each disputed finding the turn gave exactly once.

**`coderRow`** · `packages/agent-factory/src/wave/wave-views.ts:358-362` · function · ×1 files · ×1 uses

```ts
export function coderRow(key: string, { view, ownUsage, firstTurnUsage, spent }: TaskLook, place: RunPlace, tag: string | null): AgentRow
```

A started task's agent (coder or documenter), named by its key: its own usage and its time in state `running`.

**`commit`** · `packages/agent-factory/src/wave/wave-test-kit.ts:60-65` · function · ×1 files · ×2 uses

```ts
export function commit(cwd: string, file: string, text: string, message: string): string
```

**`completeRequestedCancel`** · `packages/agent-factory/src/wave/wave-task-steps.ts:207-209` · function · ×1 files · ×1 uses

```ts
export async function completeRequestedCancel(id: string): Promise<void>
```

Completes the cancel asked for the task `id`, if one is; the caller holds the task lock and no other runner lives.

**`computeWaveTable`** · `packages/agent-factory/src/wave/wave-table.ts:54-84` · function · ×1 files · ×1 uses

```ts
export async function computeWaveTable(look: WaveLook): Promise<WaveTable>
```

The table of the wave as `look` shows it, computed now.

**`configConflictText`** · `packages/agent-factory/src/wave/wave-fixes.ts:42-50` · function · ×1 files · ×1 uses

```ts
export async function configConflictText(repo: string, { kept, other, mergeBase }: { kept: ConfigSide; other: ConfigSide; mergeBase: string }): Promise<string>
```

What a fix task's request says about a `factory.yaml` in conflict: the version its worktree holds (`kept`) and where the others are.

**`contractsByStability`** · `packages/agent-factory/src/wave/contracts.ts:190-196` · function · ×1 files · ×1 uses

```ts
export function contractsByStability(names: readonly string[]): string[]
```

The plan's contracts by name, then the wave contracts by name: a wave's own contract changes during the wave, and
name order renders the same bytes for the same contracts (the prompt cache).

**`decisionEntries`** · `packages/agent-factory/src/wave/orchestration-closing.ts:48-52` · function · ×1 files · ×1 uses

```ts
export function decisionEntries(decisions: WaveDecision[], tool: string): WaveDecision[]
```

`tool`'s decisions; throws for none or naming the first incomplete one.

**`decisionsOfFact`** · `packages/agent-factory/src/wave/contracts.ts:86-88` · function · ×1 files · ×1 uses

```ts
export function decisionsOfFact(text: string): string[]
```

The decision texts of a `decisions` fact, without their keys and reasons.

**`deliverToCoderPost`** · `packages/agent-factory/src/wave/coder-delivery.ts:98-112` · function · ×1 files · ×2 uses

```ts
export async function deliverToCoderPost(address: PostAddress, post: CoderPost, onHandoverError: (error: unknown) => void): Promise<void>
```

Has the task of the coder at `address` take what waits there. A task without a record gets it at its start. A handover
to a runner of an older release goes on after the call, its failure told to `onHandoverError`.

**`findTask`** · `packages/agent-factory/src/wave/wave-task-steps.ts:67-71` · function · ×1 files · ×5 uses

```ts
export async function findTask(id: string): Promise<TaskRecord>
```

The task whose id is `id` or starts with it; a wave's pending task is refused.

**`goalsGoneFromPlan`** · `packages/agent-factory/src/wave/wave-queue.ts:112-118` · function · ×1 files · ×1 uses

```ts
export async function goalsGoneFromPlan(fold: WaveFold): Promise<string[]>
```

The goals the wave serves that are no longer in its plan.

**`handOverToOlderRunner`** · `packages/agent-factory/src/wave/older-messages.ts:30-44` · function · ×1 files · ×2 uses

```ts
export async function handOverToOlderRunner(wave: string): Promise<boolean>
```

Hands the messages waiting for the wave's orchestrator to a live runner of an older release; answers whether it did: the wave needs a poke then.

**`initialFold`** · `packages/agent-factory/src/wave/wave-record.ts:398-405` · function · ×1 files · ×1 uses

```ts
export function initialFold(declaration: WaveDeclaration): WaveFold
```

A declared wave's state: `building` (`orchestrating` with a goal), `queued` with `after` or `isQueued`.

**`isApproved`** · `packages/agent-factory/src/wave/finding-rulings.ts:37` · constant · ×1 files · ×1 uses

```ts
export const isApproved
```

Whether `review` counts as an approval, the one rule for every step that asks for one.

**`isGateProofWaitDetail`** · `packages/agent-factory/src/wave/wave-record.ts:231` · constant · ×1 files · ×1 uses

```ts
export const isGateProofWaitDetail
```

**`isOpenTask`** · `packages/agent-factory/src/wave/wave-tasks.ts:32-35` · function · ×1 files · ×1 uses

```ts
export function isOpenTask(task: FoldedTask, states: TaskStates): boolean
```

Whether the task may still change files: neither `done` nor `cancelled`.

**`isRoundsBlock`** · `packages/agent-factory/src/wave/wave-record.ts:272-274` · function · ×1 files · ×1 uses

```ts
export function isRoundsBlock(task: { state: State | null; reason: string | null; running: boolean; interrupted: boolean }): boolean
```

A wave task's block its orchestrator rules on: its rounds used up (`max_rounds: <gates or review>`) or stopped at the output limit (`output limit`), its runner gone.

**`isWaveMerge`** · `packages/agent-factory/src/wave/wave-proof-gate.ts:22-24` · function · ×1 files · ×1 uses

```ts
export async function isWaveMerge(repo: string, commit: string): Promise<boolean>
```

Whether a wave's merge, however old, produced `commit`: its gates ran on that tree, so the commit is green without a proof.

**`isWorkspaceRunning`** · `packages/agent-factory/src/wave/wave-wait.ts:65` · constant · ×1 files · ×1 uses

```ts
export const isWorkspaceRunning
```

**`keptOf`** · `packages/agent-factory/src/wave/wave-kept.ts:19-24` · function · ×1 files · ×1 uses

```ts
export async function keptOf(look: WaveLook): Promise<Kept>
```

The kept record of a final wave from its look: its runs and its tasks' facts, exactly what the look computed, and its table.

**`listWavesByStore`** · `packages/agent-factory/src/wave/wave-store.ts:341-345` · function · ×1 files · ×1 uses

```ts
export async function listWavesByStore(stores: ReadonlySet<string>): Promise<Map<string, FoldedWave[]>>
```

The waves `listWaves({ plan: store })` answers for each of `stores`, without their events, by store, from one listing of the wave links.

**`listedTasks`** · `packages/agent-factory/src/wave/wave-views.ts:57-66` · function · ×1 files · ×2 uses

```ts
export async function listedTasks(records: readonly TaskRecord[], readWaves: readonly FoldedWave[] = []): Promise<ListedTask[]>
```

The listed views of `records`, each wave read once however many of its tasks are listed; one of `readWaves`, which the caller read already, not again.

**`loneCoderSeat`** · `packages/agent-factory/src/wave/coder-seat.ts:40-43` · function · ×1 files · ×1 uses

```ts
export function loneCoderSeat(task: string): CoderSeat
```

**`messageOrchestrator`** · `packages/agent-factory/src/wave/wave-message.ts:20-40` · function · ×1 files · ×1 uses

```ts
export async function messageOrchestrator(waveId: string, message: string, origin: string | undefined): Promise<{ wave: WaveView; question: string | null; author: "owner" | "supervisor" }>
```

`origin`: the calling session. `question`: the text of the question the message answered, null when none was open.

**`messageTask`** · `packages/agent-factory/src/wave/wave-task-steps.ts:284-289` · function · ×1 files · ×2 uses

```ts
export async function messageTask(record: TaskRecord, text: string, env: RunnerEnv | undefined, speaker?: Speaker): Promise<void>
```

`tasks.message`: the checks, then the text said to the coder, then its wave poked. `speaker` absent: the factory's own word.

**`milestoneEnded`** · `packages/agent-factory/src/wave/wave-record.ts:90-92` · function · ×1 files · ×1 uses

```ts
export function milestoneEnded(stages: readonly WaveStage[]): boolean
```

Whether a milestone with its waves at `stages` has ended: every one final and one merged (a milestone with nothing merged was given up).

**`namedTaskId`** · `packages/agent-factory/src/wave/wave-task-steps.ts:123-129` · function · ×1 files · ×8 uses

```ts
export async function namedTaskId({ id, wave, key }: TaskName, action: string): Promise<string>
```

The id of the task `name` names, exactly one way; a name its wave lacks is `not_found`.

**`namedUpstreams`** · `packages/agent-factory/src/wave/wave-links.ts:194-196` · function · ×1 files · ×3 uses

```ts
export async function namedUpstreams(fold: WaveFold, waves?: readonly FoldedWave[]): Promise<Pick<WaveUpstream, "link" | "wave">[]>
```

`waveUpstreams` without their states, which run git to judge.

**`noteIgnoredKeys`** · `packages/agent-factory/src/wave/wave-update.ts:325-329` · function · ×1 files · ×1 uses

```ts
export async function noteIgnoredKeys(waveId: string, text: string): Promise<void>
```

Tells the supervisor `text`, the keys of `factory.yaml` a process of the wave ignores, unless its log holds that note; two processes at the same moment may both tell it.

**`onlyAdds`** · `packages/agent-factory/src/wave/contracts.ts:330-332` · function · ×1 files · ×1 uses

```ts
export function onlyAdds(changes: readonly ContractChange[]): boolean
```

Whether every change only adds text (a change whose old text is not known is no addition).

**`openOrchestratorQuestion`** · `packages/agent-factory/src/wave/wave-questions.ts:56-61` · function · ×1 files · ×1 uses

```ts
export function openOrchestratorQuestion(events: readonly WaveEvent[]): OrchestratorQuestion | null
```

The newest open own question; null: none.

**`openOrchestratorQuestionIndex`** · `packages/agent-factory/src/wave/wave-questions.ts:51-53` · function · ×1 files · ×1 uses

```ts
export function openOrchestratorQuestionIndex(events: readonly WaveEvent[]): number
```

The index of the newest open own question; -1 when none.

**`openWaveChains`** · `packages/agent-factory/src/wave/wave-links.ts:228-237` · function · ×1 files · ×3 uses

```ts
export function openWaveChains(waveIds: readonly string[], openWaves: readonly WaveFold[], specifications: readonly Item[]): LinkChains
```

What the waves `waveIds` wait for and what waits for them, through whole chains of links, also of other plans.
- An id is an open wave's, or a goal's that no open wave serves: a chain goes on through it
- `specifications` and `openWaves`: all of one brainstorm, since the ids of goals are unique in it only

**`orchestratorTurnAt`** · `packages/agent-factory/src/wave/wave-record.ts:616-620` · function · ×1 files · ×1 uses

```ts
export function orchestratorTurnAt(events: readonly WaveEvent[], at: string): OrchestratorTurn | null
```

The turn recorded by the wave's latest orchestrator launch at or before `at`; null: none, or one launched without a turn.

**`passedOnNoteIndex`** · `packages/agent-factory/src/wave/wave-record.ts:641-644` · function · ×1 files · ×1 uses

```ts
export function passedOnNoteIndex(task: { id: string; at: string | null }, events: readonly WaveEvent[]): number
```

The index of the last note that left the question `task` waits on since its state entry to the supervisor; -1 while
none did (an older note is about an earlier question).

**`planConflict`** · `packages/agent-factory/src/wave/wave-fixes.ts:101-111` · function · ×1 files · ×1 uses

```ts
export async function planConflict({ repo, branch, target }: CentralBranch, { from, commit: onto }: SyncConflict): Promise<PlanConflict | null>
```

The conflict of a plan's central branch, as it is now, with the commit `onto` of its target.
- Null when they do not conflict any more
- Throws `ProtectedConflictError` when a conflicting file is protected

**`pokeWaveRunner`** · `packages/agent-factory/src/wave/wave-store.ts:117-124` · function · ×1 files · ×1 uses

```ts
export async function pokeWaveRunner(id: string, env?: RunnerEnv): Promise<void>
```

Pokes the wave's runner and waits until a new one looked at the wave; one that cannot start or ends before that is `failed`, naming its release.

**`proofGate`** · `packages/agent-factory/src/wave/wave-proof-gate.ts:27-36` · function · ×1 files · ×1 uses

```ts
export async function proofGate(fold: Pick<WaveFold, "proof" | "target">): Promise<ProofGate>
```

Whether the wave's tasks may start: its gate proof (none, passed or flaky) passed, still runs, or failed.

**`proveAndWake`** · `packages/agent-factory/src/wave/gates-prove-runner.ts:19-30` · function · ×1 files · ×1 uses

```ts
export async function proveAndWake(id: string): Promise<void>
```

Runs the proof `id` until a signal stops it, then wakes whom its end concerns; a signal that comes after the end stops nothing.

**`publishedReview`** · `packages/agent-factory/src/wave/wave-views.ts:69-71` · function · ×1 files · ×1 uses

```ts
export function publishedReview<Review extends JudgedReview>({ answers: _answers, earlier: _earlier, ruled: _ruled, ...review }: Review)
```

A wave's or its task's review as published: without what only its later steps read.

**`queueMessage`** · `packages/agent-factory/src/wave/wave-task-steps.ts:299-311` · function · ×1 files · ×1 uses

```ts
export async function queueMessage({ key, wave }: PendingWaveTask, text: string, env: RunnerEnv | undefined, speaker: Speaker): Promise<QueuedMessage>
```

`tasks.message` to a wave's pending task: said into its coder's pool, where it waits until the task starts.

**`recordOrchestratorAnswer`** · `packages/agent-factory/src/wave/wave-questions.ts:121-137` · function · ×1 files · ×3 uses

```ts
export async function recordOrchestratorAnswer(wave: string, question: string | null): Promise<void>
```

Answered or returned. null: the open question without an id.
- Records nothing while a runner of an older release drives the wave
- Records the orchestrator's `answer_wait` span (contract run-facts) from the question's event on
- Pokes a building or orchestrating wave so that its orchestrator's turn comes at once

**`recordOrchestratorQuestion`** · `packages/agent-factory/src/wave/wave-questions.ts:105-113` · function · ×1 files · ×1 uses

```ts
export async function recordOrchestratorQuestion(wave: string, question: OrchestratorQuestion & { id: string }): Promise<void>
```

**`releaseStatus`** · `packages/agent-factory/src/wave/release-promotion.ts:89-113` · function · ×1 files · ×1 uses

```ts
export async function releaseStatus(repo: string): Promise<ReleaseStatus>
```

The current release against master's head of the factory's repository `repo`.

**`removeTask`** · `packages/agent-factory/src/wave/wave-task-steps.ts:334-351` · function · ×1 files · ×1 uses

```ts
export async function removeTask(record: TaskRecord, force: boolean): Promise<{ removed: string; dropped: string | null }>
```

`tasks.remove`: its branch and record deleted under the task lock, then its open wave poked, whose runner may rest
because of the task; `dropped` what `force` dropped, or null.

**`removeWaveWithTasks`** · `packages/agent-factory/src/wave/wave-remove.ts:46-87` · function · ×1 files · ×1 uses

```ts
export async function removeWaveWithTasks(waveId: string, force: boolean): Promise<{ removed: string }>
```

**`retryTask`** · `packages/agent-factory/src/wave/wave-task-steps.ts:314-317` · function · ×1 files · ×1 uses

```ts
export async function retryTask(record: TaskRecord, env: RunnerEnv | undefined): Promise<void>
```

`tasks.retry` but its message: the checked retry, then its wave poked.

**`retryWave`** · `packages/agent-factory/src/wave/wave-retry.ts:60-111` · function · ×1 files · ×1 uses

```ts
export async function retryWave(waveId: string, env: RunnerEnv | undefined, { retryBase, isPlanLanding }: RetryPlanSteps, provesRedAgain = true): Promise<RetryResult>
```

Retries the wave `waveId` names; `provesRedAgain`: a tip of its target known red is proven again, as someone asked for the retry.

**`sayToStartedCoder`** · `packages/agent-factory/src/wave/coder-delivery.ts:54-59` · function · ×1 files · ×1 uses

```ts
export async function sayToStartedCoder(record: TaskRecord, text: string, speaker: Speaker): Promise<CoderSeat>
```

Says `text` to the coder of a started task, the answer to the question it waits with if any; its pool has it then.

**`scoutCallerOf`** · `packages/agent-factory/src/wave/scout-caller.ts:37-48` · function · ×1 files · ×1 uses

```ts
export async function scoutCallerOf(dir: string, origin: string | undefined): Promise<{ caller: AgentCaller; plan: string | null; waveOverrides: WaveOverrides | null }>
```

The caller of a scout started in `dir` (a real path), the store of its plan and the overrides of the wave whose models it runs on.

**`sessionPart`** · `packages/agent-factory/src/wave/wave-views.ts:154` · constant · ×1 files · ×1 uses

```ts
export const sessionPart
```

What a row takes from a session file it has: its own calls, a session without a call has zero usage.

**`speakerOf`** · `packages/agent-factory/src/wave/wave-task-steps.ts:278-281` · function · ×1 files · ×2 uses

```ts
export function speakerOf(sender: MessageSender, origin: string | undefined): Speaker
```

Who speaks in a call by `sender`: without a calling session (`origin`) that is no orchestrator's, the owner.

**`standstillOf`** · `packages/agent-factory/src/wave/wave-tasks.ts:184-214` · function · ×1 files · ×1 uses

```ts
export function standstillOf(fold: WaveFold, states: TaskStates, views: ReadonlyMap<string, TaskView>, hasOpenQuestion: boolean): StandstillJudgement | null
```

Whether the wave stands still, and why: it builds, nothing of it runs or can start, and nobody was asked.
`views`: its started tasks by key. `hasOpenQuestion`: its orchestrator's own question is open, with or without a default.
- What the wave's runner moves on by itself is no standstill: a task stacked on a cancelled one, which it cancels, and
  one blocked on a lost engine, for which it blocks the wave

**`startPromotion`** · `packages/agent-factory/src/wave/release-promotion.ts:125-138` · function · ×1 files · ×1 uses

```ts
export async function startPromotion(repo: string, env: RunnerEnv): Promise<Promotion>
```

`release.promote`: starts the promotion of master's head of `repo`; answers it running.

**`stopWaveRunners`** · `packages/agent-factory/src/wave/wave-store.ts:145-147` · function · ×1 files · ×1 uses

```ts
export function stopWaveRunners(id: string): Promise<void>
```

Ends the wave's runners (SIGTERM: the runner cancels its commands and lets the lock go).

**`syncedWaves`** · `packages/agent-factory/src/wave/wave-sync.ts:34-52` · constant · ×1 files · ×1 uses

```ts
export const syncedWaves
```

The hooks of the waves for one sync run; `records` words what their orchestrators read of merged commits.

**`tagPrefix`** · `packages/agent-factory/src/wave/wave-record.ts:85-87` · function · ×1 files · ×1 uses

```ts
export function tagPrefix(tag: string): string
```

A milestone's tag prefix: the tag up to and including its last `/`; a one-segment tag: "".

**`turnsTime`** · `packages/agent-factory/src/wave/orchestrator-session.ts:224-226` · function · ×1 files · ×1 uses

```ts
export function turnsTime(turns: readonly Pick<SessionTurn, "began" | "last">[]): number
```

**`untoldContractChanges`** · `packages/agent-factory/src/wave/wave-record.ts:647-653` · function · ×1 files · ×1 uses

```ts
export function untoldContractChanges(events: readonly WaveEvent[], waveId: string): Extract<WaveEvent, { kind: "contract" }>[]
```

The contract changes no turn of the wave's orchestrator was told yet; never its own writes.

**`untoldMessages`** · `packages/agent-factory/src/wave/wave-record.ts:623-635` · function · ×1 files · ×1 uses

```ts
export function untoldMessages(events: readonly WaveEvent[]): { at: string; text: string; question: string | null }[]
```

The supervisor's messages no turn of the orchestrator was told yet, each with the orchestrator's question it answers (null: none).

**`updateTask`** · `packages/agent-factory/src/wave/wave-update.ts:128-191` · function · ×1 files · ×1 uses

```ts
export async function updateTask(update: TaskUpdate, env?: RunnerEnv): Promise<TaskUpdated>
```

`tasks.update`: a pending task's change appended as one `update` event, a started task's body sent to its coder and stored.
A given text replaces the whole text.

**`validateTaskSpecs`** · `packages/agent-factory/src/wave/wave-tasks.ts:240-267` · function · ×1 files · ×1 uses

```ts
export function validateTaskSpecs(raw: unknown, existing: readonly { key: string; after?: readonly string[] }[] = []): WaveTaskEntry[]
```

Checks task specs a wave adds against the keys it has: an object each, unique key of `[A-Za-z0-9._-]+`, non-empty
title, a body (`checkTaskBody`), `after` naming keys of the wave (existing or added), no cycle, `model` one of `WAVE_TIERS` when
given (never a concrete model: the wave's settings name those). Gives each a new task id. Throws a `FactoryError` `invalid`.

**`waitForTasks`** · `packages/agent-factory/src/wave/wave-wait.ts:71-93` · function · ×1 files · ×1 uses

```ts
export async function waitForTasks(watched: Watched, timeoutMs: number, signal: AbortSignal | undefined, workspaces?: WatchedWorkspaces, fallbackMs = FALLBACK_MS): Promise<WaitAnswer>
```

Waits until all watched tasks and waves rest, one needs attention, the deadline passes or nothing is watched.
`fallbackMs`: only tests set it.

**`watchedIds`** · `packages/agent-factory/src/wave/wave-wait.ts:207-219` · function · ×1 files · ×1 uses

```ts
export async function watchedIds(ids: readonly string[]): Promise<Watched>
```

The tasks and gate proofs `ids` name (an id no task has may be a proof's).

**`watchedNothing`** · `packages/agent-factory/src/wave/wave-wait.ts:63` · constant · ×1 files · ×1 uses

```ts
export const watchedNothing: Watched
```

What a wait of workspaces alone watches.

**`watchedTag`** · `packages/agent-factory/src/wave/wave-wait.ts:233-246` · function · ×1 files · ×1 uses

```ts
export function watchedTag(tag: string): Watched
```

The tasks and waves under `tag`.

**`watchedWave`** · `packages/agent-factory/src/wave/wave-wait.ts:222-230` · function · ×1 files · ×1 uses

```ts
export function watchedWave(waveId: string): Watched
```

The wave `waveId` and its started tasks.

**`waveCentral`** · `packages/agent-factory/src/wave/wave-record.ts:376` · constant · ×1 files · ×1 uses

```ts
export const waveCentral
```

The wave's central branch as the shared code of `central-worktree/` takes it.

**`waveClosed`** · `packages/agent-factory/src/wave/wave-record.ts:80` · constant · ×1 files · ×1 uses

```ts
export const waveClosed
```

**`waveDir`** · `packages/agent-factory/src/wave/wave-store.ts:62-64` · function · ×1 files · ×1 uses

```ts
export function waveDir(id: string): string
```

The wave's entry in `wavesDir()`: a link to its home.

**`waveLanding`** · `packages/agent-factory/src/wave/wave-record.ts:590-597` · function · ×1 files · ×1 uses

```ts
export function waveLanding({ declaration, fold, events }: WaveFile): Landing
```

The changelog entry of a merged or merging wave: its orchestrator's text, else what its closing says the owner can do
now, else its tasks' titles.

**`waveLockPath`** · `packages/agent-factory/src/wave/wave-store.ts:52` · re-export · ×1 files · ×1 uses

Defined in [`packages/agent-factory/src/base/home.ts`](base/home.ts.md#interface-waveLockPath)

**`waveMerges`** · `packages/agent-factory/src/wave/wave-store.ts:466-471` · function · ×1 files · ×1 uses

```ts
export async function waveMerges(repo: string): Promise<MergeOfWave[]>
```

The merges of `repo`'s linked waves, however old; reads only the waves not known as ended. One that cannot be read is
left out: a caller must take a commit missing here as not merged.

**`waveNeedsAttention`** · `packages/agent-factory/src/wave/wave-views.ts:124-126` · function · ×1 files · ×1 uses

```ts
export function waveNeedsAttention(look: { view: WaveView }): boolean
```

It waits for the supervisor (invariant 8): resting `blocked` or interrupted, or stuck (whether or not its runner has
rested yet).

**`wavePath`** · `packages/agent-factory/src/wave/wave-store.ts:52` · re-export · ×1 files · ×1 uses

Defined in [`packages/agent-factory/src/base/home.ts`](base/home.ts.md#interface-wavePath)

**`wavePokePath`** · `packages/agent-factory/src/wave/wave-store.ts:77-79` · function · ×1 files · ×1 uses

```ts
export function wavePokePath(id: string): string
```

The poke marker: present while a poke has not been looked at yet.

**`waveReviewsDir`** · `packages/agent-factory/src/wave/wave-store.ts:82-84` · function · ×1 files · ×2 uses

```ts
export function waveReviewsDir(id: string): string
```

The reviewer's sessions and patch files of the wave.

**`waveSlotDependencies`** · `packages/agent-factory/src/wave/wave-store.ts:418-421` · function · ×1 files · ×1 uses

```ts
export function waveSlotDependencies(wave: Pick<WaveDeclaration, "plan" | "dependencies">): SlotDependencies | undefined
```

The `.deps` links of a wave's pi-slots: its declaration's dependencies as shared checkouts of its plan; undefined without a plan.

**`waveTable`** · `packages/agent-factory/src/wave/wave-table.ts:36-39` · function · ×1 files · ×1 uses

```ts
export async function waveTable(waveId: string): Promise<WaveTable>
```

The wave `waveId`'s table: its kept one once final, else computed now.

**`waveTaskViews`** · `packages/agent-factory/src/wave/wave-views.ts:81-104` · function · ×1 files · ×1 uses

```ts
export async function waveTaskViews(
  fold: WaveFold,
): Promise<{ states: TaskStates; looks: Map<string, TaskLook>; views: Map<string, TaskView>; spents: Map<string, Spent<State | "gates">["ms"]>; missing: WaveFold["tasks"] }>
```

The looks of the wave's started tasks by key (`taskLook`), with their views and wall time by state as maps of their
own. A started task whose record is gone (removed) or invalid counts as `cancelled`, it never finishes, and is listed in
`missing`: its agent's usage is unknown.

**`waveTasksMerged`** · `packages/agent-factory/src/wave/wave-record.ts:82` · constant · ×1 files · ×1 uses

```ts
export const waveTasksMerged
```

A wave past building: its tasks are all merged into its central branch and no message or handoff wakes its orchestrator.

**`wavesDir`** · `packages/agent-factory/src/wave/wave-store.ts:52` · re-export · ×1 files · ×1 uses

Defined in [`packages/agent-factory/src/base/home.ts`](base/home.ts.md#interface-wavesDir)

**`withUnstartedWaves`** · `packages/agent-factory/src/wave/wave-remove.ts:111-128` · function · ×1 files · ×1 uses

```ts
export async function withUnstartedWaves<Answer>(ids: readonly string[], env: RunnerEnv | undefined, act: (removeAll: () => Promise<void>) => Promise<Answer>): Promise<Answer>
```

Runs `act` while none of the waves `ids` can start: their runners are stopped and their locks held.
- `removeAll` deletes the waves with their empty central branches, after one more look for tasks added meanwhile
- `refused` before `act` runs, naming every wave that started, holds tasks or is named by another wave's `after`
- Waves still there afterwards are poked again, however it ended

**`writePlanContract`** · `packages/agent-factory/src/wave/contracts.ts:582-584` · function · ×1 files · ×1 uses

```ts
export async function writePlanContract(plan: string, name: string, op: unknown): Promise<AppliedContract>
```

The architect's `contract_write`: `contracts.apply` on the plan's contract `name`, created if new; no wave lists it.

**`writeWaveContract`** · `packages/agent-factory/src/wave/contracts.ts:574-579` · function · ×1 files · ×1 uses

```ts
export async function writeWaveContract(waveId: string, plan: string, name: string, op: unknown): Promise<AppliedContract>
```

The orchestrator's `contract_write`: `contracts.apply` on the plan's contract `name`, created if new; the wave lists it from then on.
