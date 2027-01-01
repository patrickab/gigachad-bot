# `packages/agent-factory/src/task`

Carries one factory task from launch through its agent's work, checks and review to the merge into its target branch.

A task is one coding agent working on its own branch towards one requested change. Waves (groups of tasks reviewed and landed together), plans and workspaces (long-lived branches of agents outside the factory) land their branches through the merge step here too, so each moves the target under the same lock and only to a commit that holds the target's current tip; a workspace may skip the gates and the queue.

Launching creates the branch, stores the task's record and starts `runner.ts` as a detached process, which leases a reusable worktree and runs the agent there, so the work outlives its caller; until that runner holds the task, a mark of the launching process makes it read as running, and a failed launch undoes its steps and names what stayed. The agent is a thread on the agent engine, whose rounds the runner drives through `thread-task.ts`; it and the factory's Pi plugin call the shared operations in `ops.ts`. A coder whose run ends on a provider's rate limit may be run again after a wait; for a wait of ten minutes or more until a known reset the runner gives the worktree up, unless some work cannot be committed, and leases one again. A coder and its partner, the wave's orchestrator or a supervisor, write through a message pool: `coder-inbox.ts` fetches what waits for the coder and pauses the task while its question without a default is open. A coder hands its work over with the tool `coder_done` (`coder-hand-over.ts`), which also gives its commit's message; the hand-over goes into the session log, from which `task-views.ts` takes the task's handoff. After a coder's turn `pipeline.ts` checks the change: a problem opens another round with feedback, a round without any change ends the task without a merge unless it resolves a conflict, a pass rests a wave's task until the wave reviews it or lets it merge, and sends any other task to `merge.ts`. There `prepare-branch.ts` commits the branch and brings the target in, `landing-commit.ts` builds what lands (one commit, a merge commit, or a clean history that leaves the branch's own commits out of the target's), and `merge.ts` hands it to the package `merge-queue`, which queues merges per target, has the merge gates run (one run for several waiting merges where `factory.yaml` sets `merge_batch` above 1) and moves the target; `after-merge.ts` then installs what a changed lockfile needs. A lone task's landing is also recorded with who made it. Where a landing is pushed and other hosts landed meanwhile, the merge of both has to pass the landing's gates before it is pushed; a landing whose checks refuse its push stays on the local branch, and `land-hook.ts` has a later push that holds it pass its gates too. How a task is doing is folded from the `factory-*` entries of its session log, while its JSON record says which repository, branch and session it belongs to. A broken environment, an exhausted limit, a lost engine or, at a run's end, message pools out of reach leaves the task `blocked`. A task whose runner died while `running` or `merging` reads as interrupted until the next runner opens its session, which records it as `blocked`, or as merged when its merge had landed. A cancel is stored beside the task's record and recorded in the log once the runner is stopped (`thread-task.ts`, `ops.ts`): the task ends `cancelled`, or `done` when its merge had landed.

## Boundaries

- Views and worktree syncs must not read the wave or plan areas themselves: their caller hands in the wave's state and the facts about the target branch
- A moved target is reported through `targetMoved` of `central-worktree/`, which starts a separate process: bringing the branches below it up to date needs code of higher areas this directory may not import, its entry process `runner.ts` excepted
- Task steps that read or change the task's wave belong to the wave area, not here, except that `runner.ts` reads the task's wave, wakes it and completes a requested cancel through the wave area
- The functions of the task state fold, the output limits and the commit message rules do no I/O
- A task's session log is written by the process that hosts its coder, or by the holder of the task's lock when it cancels a task no runner works; others read it. Agents, supervisors and the owner reach a coder through its message pool, the factory's own commands go through the inbox file while a runner lives, else as the argument of a new runner

## Where to change

- Change what is checked after a coder's turn, or when the coder gets another round: `packages/agent-factory/src/task/pipeline.ts`, `packages/agent-factory/src/task/state.ts`
- Add a task state or log entry (raise the snapshot version with it): `packages/agent-factory/src/task/state.ts`, `packages/agent-factory/src/task/task-views.ts`
- Change what a message does to a task in a given state: `packages/agent-factory/src/task/coder-inbox.ts`, `packages/agent-factory/src/task/coder-messages.ts`, `packages/agent-factory/src/task/ops.ts`
- Change when a task accepts or refuses an action such as retry, cancel or remove: `packages/agent-factory/src/task/task-views.ts`
- Add a field to what a task asks for: `packages/agent-factory/src/task/task-shape.ts`
- Change what commits a landing puts on the target: `packages/agent-factory/src/task/landing-commit.ts`, `packages/agent-factory/src/task/merge.ts`
- Change what follows a lone task's landing: record, push, after-landing commands, sync of what lands on the target: `packages/agent-factory/src/task/land-hook.ts`, `packages/agent-factory/src/task/ops.ts`

## Parent

- [`packages/agent-factory/src/`](../src.md)

## Contents

| Name                                               | Description |
| -------------------------------------------------- | --- |
| [`after-merge.ts`](task/after-merge.ts.md)         | Runs a repository's after-merge hooks, such as package installs, in the primary checkout when lockfiles changed. |
| [`coder-hand-over.ts`](task/coder-hand-over.ts.md) | Follows how a coder or documenter hands over each round's result and commit message, and logs accepted ones. |
| [`coder-inbox.ts`](task/coder-inbox.ts.md)         | Fetches a coder's messages from its pool, gives them to the coder and tells which of its questions pauses the task. |
| [`coder-messages.ts`](task/coder-messages.ts.md)   | Decides whether a message waiting for a resting task's coder starts a new run of that task. |
| [`commitmsg.ts`](task/commitmsg.ts.md)             | Builds the commit messages of tasks, goals, plans and workspaces and refuses what a commit may not carry |
| [`core-test-kit.ts`](task/core-test-kit.ts.md)     | Shared test kit for the factory's process tests: temporary git repos, factory homes and helpers. |
| [`diff-pages.ts`](task/diff-pages.ts.md)           | Splits a diff or other long text into numbered parts small enough for one tool answer to an agent. |
| [`findings.ts`](task/findings.ts.md)               | Gives review findings their ids, reads recorded ones of any age and writes them as text for agents and answers. |
| [`gate-progress.ts`](task/gate-progress.ts.md)     | Publishes how far the checks (gates) of a running landing are, so a user can see progress and estimate the rest. |
| [`gates.ts`](task/gates.ts.md)                     | Runs a repository's gate commands (checks such as tests and lint) on a worktree and decides pass, flaky or fail. |
| [`hand-over-text.ts`](task/hand-over-text.ts.md)   | Reads a coder's handed-over result from the task log, writes it as Markdown and tells whether something is open. |
| [`land-hook.ts`](task/land-hook.ts.md)             | Does what follows a landing on a target branch: pushes it upstream and runs the repository's after-landing commands. |
| [`landing-commit.ts`](task/landing-commit.ts.md)   | Builds the commits a landing puts on the target branch, with the module map and changelog rendered into the topmost. |
| [`launch.ts`](task/launch.ts.md)                   | Starts factory tasks in the background, sends messages to their agents, and stops or deletes them. |
| [`map-gaps.ts`](task/map-gaps.ts.md)               | Finds where a change left the repository's map outdated: missing file headers, stale overviews, stale file notes. |
| [`merge.ts`](task/merge.ts.md)                     | Hands a landing to the merge queue and turns its answer into a result: merged, failed, conflict, gate failure and more. |
| [`ops.ts`](task/ops.ts.md)                         | Carries out what happens to one factory task: start, retry, cancel, take a message, end a round, merge. |
| [`output-limits.ts`](task/output-limits.ts.md)     | Decides when an agent has written too much output: a task's agent must report or stop, an orchestrator is reminded. |
| [`pipeline.ts`](task/pipeline.ts.md)               | Decides what follows a coder's turn: gates, change checks, feedback round, review or merge. |
| [`prepare-branch.ts`](task/prepare-branch.ts.md)   | Gets a task's branch ready to land: commits, squashes, brings in the target, and saves the work of dead tasks. |
| [`review-browser.ts`](task/review-browser.ts.md)   | Runs the reviewer's browser commands, confined to the preview of the change under review. |
| [`reviewer.ts`](task/reviewer.ts.md)               | Runs the reviewer agent on a diff and turns the verdict it hands over into the review's result. |
| [`runner.ts`](task/runner.ts.md)                   | Background process that runs a task's agent for one command in a leased worktree until the task rests. |
| [`session-inbox.ts`](task/session-inbox.ts.md)     | Reads a task's session log from outside and keeps the file queue of factory commands for its runner. |
| [`state.ts`](task/state.ts.md)                     | Defines a task's states and log entries, rebuilds a task from its log and words the coder's feedback. |
| [`task-shape.ts`](task/task-shape.ts.md)           | Defines, validates and renders what a task asks for: one text, or change, contracts and tests. |
| [`task-steps.ts`](task/task-steps.ts.md)           | Task steps that need no wave: its diff, a command to a resting task, and the work a removal would drop. |
| [`task-views.ts`](task/task-views.ts.md)           | Builds the view of a task that clients see: state, usage, timeline and the actions it accepts now. |
| [`tasks.ts`](task/tasks.ts.md)                     | Stores the factory's list of tasks, one JSON record per task, and each task's start command, lock and markers. |
| [`thread-task.ts`](task/thread-task.ts.md)         | Runs a task's coder or documenter as an agent thread on the engine and drives its rounds to the merge. |
| [`upstream-runner.ts`](task/upstream-runner.ts.md) | Script that brings what other hosts landed into a repository's local branch, for a host catching up. |
| [`upstream.ts`](task/upstream.ts.md)               | Keeps a target branch in step with its remote upstream, which other hosts land work on too. |
| [`worktree-sync.ts`](task/worktree-sync.ts.md)     | Decides when a running coder's worktree gets its moved target, and refuses its file tools' writes outside that worktree. |

## Entry points

- [`packages/agent-factory/src/task/runner.ts`](task/runner.ts.md) — Detached runner process of a factory task, started as `bun runner.ts <taskId> ... <message>`
- [`packages/agent-factory/src/task/upstream-runner.ts`](task/upstream-runner.ts.md) — Command that syncs a repository's branch with its upstream on a catching-up host

## Imports from

- [`packages/agent-factory/src/`](../src.md)
- [`packages/agent-factory/src/agents/`](agents.md)
- [`packages/agent-factory/src/base/`](base.md)
- [`packages/agent-factory/src/central-worktree/`](central-worktree.md)
- [`packages/agent-factory/src/plan/`](plan.md)
- [`packages/agent-factory/src/pool/`](pool.md)
- [`packages/agent-factory/src/wave/`](wave.md)

## Imported by

- [`factory/`](../../../factory.md)
- [`packages/agent-factory/scripts/`](../scripts.md)
- [`packages/agent-factory/src/`](../src.md)
- [`packages/agent-factory/src/actions/`](actions.md)
- [`packages/agent-factory/src/agents/`](agents.md)
- [`packages/agent-factory/src/central-worktree/`](central-worktree.md)
- [`packages/agent-factory/src/notify/`](notify.md)
- [`packages/agent-factory/src/pi/`](pi.md)
- [`packages/agent-factory/src/plan/`](plan.md)
- [`packages/agent-factory/src/scenarios/`](scenarios.md)
- [`packages/agent-factory/src/stats/`](stats.md)
- [`packages/agent-factory/src/views/`](views.md)
- [`packages/agent-factory/src/wave/`](wave.md)
- [`packages/agent-factory/src/workspace/`](workspace.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TaskRecord`](task/tasks.ts.md#interface-TaskRecord) | interface | ×22 | ×76 |  | `packages/agent-factory/src/task/tasks.ts:28-59` |
| [`RunnerEnv`](base/spawn.ts.md#interface-RunnerEnv) | re-export | ×15 | ×43 | from packages/agent-factory/src/base/spawn.ts | `packages/agent-factory/src/task/launch.ts:46` |
| [`isFinal`](task/state.ts.md#interface-isFinal) | constant | ×15 | ×17 |  | `packages/agent-factory/src/task/state.ts:32` |
| [`tasksWithIds`](task/tasks.ts.md#interface-tasksWithIds) | function | ×13 | ×15 | The records of the tasks `ids` by id, oldest first, reading no other; a missing or invalid one is left out. | `packages/agent-factory/src/task/tasks.ts:219-221` |
| [`readTask`](task/tasks.ts.md#interface-readTask) | function | ×9 | ×14 | The record in `&lt;id>.json`. Throws an `Error` naming the file when `id` is no task id or the file is invalid. | `packages/agent-factory/src/task/tasks.ts:164-174` |
| [`localBranchExists`](task/launch.ts.md#interface-localBranchExists) | function | ×8 | ×16 |  | `packages/agent-factory/src/task/launch.ts:48-51` |
| [`sessionSummary`](task/task-views.ts.md#interface-sessionSummary) | function | ×7 | ×7 | The summary of the session (none: empty), from `cachedSummary`. | `packages/agent-factory/src/task/task-views.ts:192-194` |
| [`listTasks`](task/tasks.ts.md#interface-listTasks) | function | ×5 | ×5 | Every task, oldest first; only those of `repo` when given. Reads every record: with the ids known, use `tasksWithIds`,… | `packages/agent-factory/src/task/tasks.ts:213-216` |
| [`readScouts`](task/task-views.ts.md#interface-readScouts) | function | ×5 | ×6 | The scouts started for `caller`, oldest first; their sessions from the caller's agent records. | `packages/agent-factory/src/task/task-views.ts:270-284` |
| [`readStoredTask`](task/tasks.ts.md#interface-readStoredTask) | function | ×5 | ×8 | The task's record; null only when none is stored. Any other failure throws as `readTask`. | `packages/agent-factory/src/task/tasks.ts:177-185` |
| [`requireTarget`](task/launch.ts.md#interface-requireTarget) | function | ×5 | ×5 | Refuses a `branch` that does not exist in `repo` or holds no committed `factory.yaml`. | `packages/agent-factory/src/task/launch.ts:54-59` |
| [`CommitMessage`](task/commitmsg.ts.md#interface-CommitMessage) | unknown | ×4 | ×8 |  | `packages/agent-factory/src/task/commitmsg.ts:19` |
| [`lastFactoryState`](task/session-inbox.ts.md#interface-lastFactoryState) | function | ×4 | ×4 | The data of the last `factory-state` entry of the session file, `undefined` before the first. | `packages/agent-factory/src/task/session-inbox.ts:31-34` |
| [`liveRunners`](task/launch.ts.md#interface-liveRunners) | function | ×4 | ×4 | The task's live runner: the holder of its lock (`lockRunner`), named by the task's session id, but no user's Pi; as a… | `packages/agent-factory/src/task/launch.ts:436-439` |
| [`messageTask`](task/launch.ts.md#interface-messageTask) | function | ×4 | ×4 | The text `text` for the task's coder, past its message pool. A live runner holds the task: one line in its inbox, which… | `packages/agent-factory/src/task/launch.ts:366-428` |
| [`requireCommitTitle`](task/commitmsg.ts.md#interface-requireCommitTitle) | function | ×4 | ×4 | Throws `invalid`; `what` names the field. | `packages/agent-factory/src/task/commitmsg.ts:44-46` |
| [`saveDeadTaskWork`](task/prepare-branch.ts.md#interface-saveDeadTaskWork) | function | ×4 | ×4 | Saves a dead task holder's work before the pool resets or removes its folder: committed on its branch (contract… | `packages/agent-factory/src/task/prepare-branch.ts:113-126` |
| [`taskLockPath`](task/tasks.ts.md#interface-taskLockPath) | function | ×4 | ×6 |  | `packages/agent-factory/src/task/tasks.ts:111-113` |
| [`taskMarkdown`](task/task-shape.ts.md#interface-taskMarkdown) | function | ×4 | ×7 | The task's text as markdown: what its coder, its reviewer and every view read. | `packages/agent-factory/src/task/task-shape.ts:78-88` |
| [`writeTask`](task/tasks.ts.md#interface-writeTask) | function | ×4 | ×9 |  | `packages/agent-factory/src/task/tasks.ts:159-161` |
| [`INFRA_EXIT`](task/state.ts.md#interface-INFRA_EXIT) | constant | ×3 | ×3 | Exit code of a hook or gate whose environment is broken (missing packages, tools, services): not the coder's to fix. | `packages/agent-factory/src/task/state.ts:397` |
| [`LaunchInput`](task/launch.ts.md#interface-LaunchInput) | interface | ×3 | ×3 |  | `packages/agent-factory/src/task/launch.ts:145-190` |
| [`MergeIntentData`](task/state.ts.md#interface-MergeIntentData) | interface | ×3 | ×5 | Written right before the step of a merge that cannot be undone, so a session that dies during it can tell on resume… | `packages/agent-factory/src/task/state.ts:99-104` |
| [`MergeResult`](task/merge.ts.md#interface-MergeResult) | type | ×3 | ×3 | How a merge ended. `merged`: the main branch is at the task's commit (`merge.ok`). `failed`: nothing was merged, the… | `packages/agent-factory/src/task/merge.ts:127-133` |
| [`OUTPUT_LIMIT_REASON`](task/output-limits.ts.md#interface-OUTPUT_LIMIT_REASON) | constant | ×3 | ×4 | The reason a task rests `blocked` with after its stop. | `packages/agent-factory/src/task/output-limits.ts:22` |
| [`SessionSummary`](task/task-views.ts.md#interface-SessionSummary) | interface | ×3 | ×5 | What a task's session file says (`sessionSummary`): a function of its content only. `usage` unrounded. | `packages/agent-factory/src/task/task-views.ts:46-75` |
| [`Spent`](task/state.ts.md#interface-Spent) | type | ×3 | ×4 | Wall time by key of the closed spans (ms); `since`: when the open span began. Computed while folding, never stored. A… | `packages/agent-factory/src/task/state.ts:110` |
| [`TaskLook`](task/task-views.ts.md#interface-TaskLook) | type | ×3 | ×10 | What `taskLook` answers. | `packages/agent-factory/src/task/task-views.ts:312` |
| [`answeredFinding`](task/findings.ts.md#interface-answeredFinding) | function | ×3 | ×3 |  | `packages/agent-factory/src/task/findings.ts:146-148` |
| [`deleteTask`](task/launch.ts.md#interface-deleteTask) | function | ×3 | ×3 | Removes the task's own branch (through git), its record, its runner log, its lock and its inbox. The session file stays. | `packages/agent-factory/src/task/launch.ts:472-481` |
| [`failingTests`](task/gates.ts.md#interface-failingTests) | function | ×3 | ×3 | The failing test names in a run's output, at most `limit`, in order and without repeats. | `packages/agent-factory/src/task/gates.ts:129-140` |
| [`findingText`](task/findings.ts.md#interface-findingText) | function | ×3 | ×3 | The whole finding as a Markdown list item with its id, for the agent that fixes it, rules on it or reviews again. | `packages/agent-factory/src/task/findings.ts:63-66` |
| [`indexedTasks`](task/tasks.ts.md#interface-indexedTasks) | function | ×3 | ×4 | Every task's index line, in no order; reads only the records the index lacks, and adds them to it. An invalid record is… | `packages/agent-factory/src/task/tasks.ts:224-234` |
| [`isEngineBlock`](task/state.ts.md#interface-isEngineBlock) | function | ×3 | ×3 |  | `packages/agent-factory/src/task/state.ts:38-40` |
| [`minorFindings`](task/state.ts.md#interface-minorFindings) | function | ×3 | ×3 | The findings of a review's `round` that never start a fix round, as published. | `packages/agent-factory/src/task/state.ts:84-90` |
| [`newFindings`](task/findings.ts.md#interface-newFindings) | function | ×3 | ×5 | What a review found itself: its findings without those carried over, which its `earlier` names. | `packages/agent-factory/src/task/findings.ts:142-144` |
| [`refusal`](task/task-views.ts.md#interface-refusal) | function | ×3 | ×3 | Why the task refuses `action`, null when it takes it: the one check of each task action, which its handler throws and… | `packages/agent-factory/src/task/task-views.ts:397-426` |
| [`requireLandingCommit`](task/commitmsg.ts.md#interface-requireLandingCommit) | function | ×3 | ×3 | Throws `invalid` for a goal's or plan's message a commit may not carry; `where` names the field, e.g. `commit`. | `packages/agent-factory/src/task/commitmsg.ts:70-75` |
| [`runGates`](task/gates.ts.md#interface-runGates) | function | ×3 | ×3 | Runs the gates of `list` on `tree` up to the first failing one; a run with a step leaves its gate fact. | `packages/agent-factory/src/task/gates.ts:197-207` |
| [`selectionText`](task/gates.ts.md#interface-selectionText) | function | ×3 | ×3 | A selection for reading: `12/103` or `all: &lt;reason>`. | `packages/agent-factory/src/task/gates.ts:59-61` |
| [`tagInGroup`](task/tasks.ts.md#interface-tagInGroup) | function | ×3 | ×3 | Whether `tag` is `group` or lies under it: `a` holds `a/b`, not `ab`. | `packages/agent-factory/src/task/tasks.ts:76-78` |
| [`taskLook`](task/task-views.ts.md#interface-taskLook) | function | ×3 | ×6 | The task as clients see it, its coder's own usage (no reviews, no scouts; null: unknown, its session file missing while… | `packages/agent-factory/src/task/task-views.ts:319-375` |
| [`tasksDir`](task/tasks.ts.md#interface-tasksDir) | function | ×3 | ×4 |  | `packages/agent-factory/src/task/tasks.ts:90-92` |
| [`CHANGELOG_FORMAT`](task/commitmsg.ts.md#interface-CHANGELOG_FORMAT) | unknown | ×2 | ×3 |  | `packages/agent-factory/src/task/commitmsg.ts:19` |
| [`CONFLICT_TASKS`](task/state.ts.md#interface-CONFLICT_TASKS) | constant | ×2 | ×2 | How many conflict rounds in a row a task gets, and conflict tasks (`conflict-&lt;n>`) a wave; the next conflict blocks it. | `packages/agent-factory/src/task/state.ts:394` |
| [`CleanLanding`](task/landing-commit.ts.md#interface-CleanLanding) | interface | ×2 | ×2 | How a branch lands with a clean history (contract landed-history): the target shows a commit per goal and the landing's… | `packages/agent-factory/src/task/landing-commit.ts:28-33` |
| [`FailedGateRun`](task/merge.ts.md#interface-FailedGateRun) | type | ×2 | ×2 | The gate run of a failed merge gate: its `failing` step is set. | `packages/agent-factory/src/task/merge.ts:115` |
| [`GateTracker`](task/gate-progress.ts.md#interface-GateTracker) | interface | ×2 | ×3 |  | `packages/agent-factory/src/task/gate-progress.ts:115-122` |
| [`GateTree`](task/gates.ts.md#interface-GateTree) | interface | ×2 | ×2 |  | `packages/agent-factory/src/task/gates.ts:76-94` |
| [`RUNNER_START_WAIT_MS`](task/launch.ts.md#interface-RUNNER_START_WAIT_MS) | constant | ×2 | ×2 | How long a start, or a retry of an interrupted task, waits for its runner to write a state or end; a wave's start for… | `packages/agent-factory/src/task/launch.ts:44` |
| [`ReviewerRun`](task/reviewer.ts.md#interface-ReviewerRun) | interface | ×2 | ×4 |  | `packages/agent-factory/src/task/reviewer.ts:102-121` |
| [`Snapshot`](task/state.ts.md#interface-Snapshot) | interface | ×2 | ×3 | What the extension knows about its task: rebuilt from the session's entries, updated with every entry it writes. | `packages/agent-factory/src/task/state.ts:126-181` |
| [`StructuredBody`](task/task-shape.ts.md#interface-StructuredBody) | type | ×2 | ×2 | A task as fields, as stored: every list present. | `packages/agent-factory/src/task/task-shape.ts:24-28` |
| [`TASK_BODY_PROPERTIES`](task/task-shape.ts.md#interface-TASK_BODY_PROPERTIES) | constant | ×2 | ×2 | pi-schema properties of a task's body, shared by every action and tool that writes a task. | `packages/agent-factory/src/task/task-shape.ts:93-112` |
| [`TASK_ENTRY`](task/core-test-kit.ts.md#interface-TASK_ENTRY) | constant | ×2 | ×3 |  | `packages/agent-factory/src/task/core-test-kit.ts:246` |
| [`Task`](task/state.ts.md#interface-Task) | interface | ×2 | ×2 |  | `packages/agent-factory/src/task/state.ts:78-81` |
| [`TaskWave`](task/task-views.ts.md#interface-TaskWave) | type | ×2 | ×4 | What a task's view reads of its wave, read by its caller (the wave tier's `taskWave`): null outside one, `removed` when… | `packages/agent-factory/src/task/task-views.ts:43` |
| [`VERDICT_ENDING`](task/reviewer.ts.md#interface-VERDICT_ENDING) | constant | ×2 | ×3 | The line of a review's prompt that names the tool which ends it. | `packages/agent-factory/src/task/reviewer.ts:100` |
| [`agreedCommitMessage`](task/commitmsg.ts.md#interface-agreedCommitMessage) | function | ×2 | ×3 | The message of a workspace's landing: a title of any form, then optionally a blank line and a body of any form.… | `packages/agent-factory/src/task/commitmsg.ts:118-127` |
| [`checkTaskBody`](task/task-shape.ts.md#interface-checkTaskBody) | function | ×2 | ×2 | The body in `raw`, whose fields have the shapes of `TASK_BODY_PROPERTIES` (an action's schema checked them, or the… | `packages/agent-factory/src/task/task-shape.ts:52-66` |
| [`commitText`](task/commitmsg.ts.md#interface-commitText) | function | ×2 | ×2 | The message as `git commit -m` takes it. | `packages/agent-factory/src/task/commitmsg.ts:130-132` |
| [`droppedWork`](task/task-steps.ts.md#interface-droppedWork) | function | ×2 | ×3 | What removing the task would drop; refused (detail `force`) without `force` when that is anything. `landed`: its… | `packages/agent-factory/src/task/task-steps.ts:66-75` |
| [`earlierFindingsSection`](task/findings.ts.md#interface-earlierFindingsSection) | function | ×2 | ×2 | The prompt lines on the earlier findings a review is told of: those it has to settle, then those closed by a ruling. | `packages/agent-factory/src/task/findings.ts:97-117` |
| [`findingIdFaults`](task/findings.ts.md#interface-findingIdFaults) | function | ×2 | ×2 | What is wrong with the ids `named` in `field` of a hand-over, where each of `due` has to be named exactly once. | `packages/agent-factory/src/task/findings.ts:69-79` |
| [`gateStepPassed`](task/gates.ts.md#interface-gateStepPassed) | function | ×2 | ×4 | Whether a gate step passed: exit 0, not killed. | `packages/agent-factory/src/task/gates.ts:249-251` |
| [`isCancelRequested`](task/tasks.ts.md#interface-isCancelRequested) | function | ×2 | ×4 |  | `packages/agent-factory/src/task/tasks.ts:151-153` |
| [`isHeldByPi`](task/tasks.ts.md#interface-isHeldByPi) | function | ×2 | ×2 | Whether a user's Pi session holds the task's lock (`lockTaskInPi`): it works the task, and there is no runner. The mark… | `packages/agent-factory/src/task/tasks.ts:304-306` |
| [`keepReviewedTree`](task/reviewer.ts.md#interface-keepReviewedTree) | function | ×2 | ×2 | Keeps the tree of `revision` in git for good, by `refs/factory/reviewed/&lt;tree>`; answers its id. | `packages/agent-factory/src/task/reviewer.ts:139-143` |
| [`launchTask`](task/launch.ts.md#interface-launchTask) | function | ×2 | ×2 |  | `packages/agent-factory/src/task/launch.ts:192-271` |
| [`lockTask`](task/tasks.ts.md#interface-lockTask) | function | ×2 | ×3 | Takes the task's lock for this process. Throws a `busy` FactoryError of one sentence while a live process holds it. | `packages/agent-factory/src/task/tasks.ts:271-273` |
| [`messageText`](task/state.ts.md#interface-messageText) | function | ×2 | ×5 | The text of a message's content (`contentText`). | `packages/agent-factory/src/task/state.ts:340-342` |
| [`needsAttention`](task/task-views.ts.md#interface-needsAttention) | function | ×2 | ×2 | It rests and waits for someone: every resting state but `done`. | `packages/agent-factory/src/task/task-views.ts:437-439` |
| [`playedSettlements`](task/core-test-kit.ts.md#interface-playedSettlements) | function | ×2 | ×2 | What a played reviewer says of the earlier findings its `prompt` lists for settling: each is settled, or none… | `packages/agent-factory/src/task/core-test-kit.ts:194-198` |
| [`readFactoryStates`](task/session-inbox.ts.md#interface-readFactoryStates) | function | ×2 | ×2 | The `factory-state` entries of the session file so far: how many, and the data of the last one. | `packages/agent-factory/src/task/session-inbox.ts:15-18` |
| [`rebuild`](task/state.ts.md#interface-rebuild) | function | ×2 | ×3 | The task of a session branch, or undefined when the branch holds no `factory-task` entry. Unknown `factory-*` entries… | `packages/agent-factory/src/task/state.ts:324-332` |
| [`reviewDiffFile`](task/reviewer.ts.md#interface-reviewDiffFile) | constant | ×2 | ×2 | Where `runReviewer` keeps the diff it served. | `packages/agent-factory/src/task/reviewer.ts:136` |
| [`reviewVerdictFrom`](task/state.ts.md#interface-reviewVerdictFrom) | function | ×2 | ×2 | The verdict a review log records for a run: one that did not end `ok` judged nothing. | `packages/agent-factory/src/task/state.ts:411-414` |
| [`runReviewer`](task/reviewer.ts.md#interface-runReviewer) | function | ×2 | ×2 | One run of a reviewer child: the diff behind `read_diff`, the verdict what it hands over. | `packages/agent-factory/src/task/reviewer.ts:146-176` |
| [`scoutLastFacts`](task/task-views.ts.md#interface-scoutLastFacts) | function | ×2 | ×2 | The end of each scout that ended, by agent handle. | `packages/agent-factory/src/task/task-views.ts:287-289` |
| [`sessionTask`](task/tasks.ts.md#interface-sessionTask) | function | ×2 | ×2 | The record of the task whose Pi session is `sessionId`. Reads every record: for a user's own Pi, which knows no task… | `packages/agent-factory/src/task/tasks.ts:254-256` |
| [`signalTaskChanged`](task/tasks.ts.md#interface-signalTaskChanged) | function | ×2 | ×3 | Tells watchers of `tasksDir()` to read the task again; call it once the news can be read in the task's log. Never… | `packages/agent-factory/src/task/tasks.ts:134-140` |
| [`stopAllRunners`](task/core-test-kit.ts.md#interface-stopAllRunners) | function | ×2 | ×2 | Stops the runners of every wave and task of the factory home, as a case's cleanup does. | `packages/agent-factory/src/task/core-test-kit.ts:59-63` |
| [`stopRunners`](task/launch.ts.md#interface-stopRunners) | function | ×2 | ×2 | Ends the task's runners (SIGTERM: the runner aborts its run and frees its pi-slot). | `packages/agent-factory/src/task/launch.ts:442-444` |
| [`stopToolServer`](task/core-test-kit.ts.md#interface-stopToolServer) | function | ×2 | ×2 | Stops the tool server of the test's home, which outlives the runners that started it. The lock's holder is read at each… | `packages/agent-factory/src/task/core-test-kit.ts:98-105` |
| [`summarize`](task/task-views.ts.md#interface-summarize) | function | ×2 | ×2 | The plugin's reducer (`rebuild`), and what it leaves out: usage, the coder's last message (its answer to the commit… | `packages/agent-factory/src/task/task-views.ts:91-145` |
| [`taskLastFacts`](task/task-views.ts.md#interface-taskLastFacts) | function | ×2 | ×2 | The last fact its records hold of each run of the task, by agent handle: its coder's last state entry, its scouts' ends. | `packages/agent-factory/src/task/task-views.ts:292-295` |
| [`taskTimeline`](task/task-views.ts.md#interface-taskTimeline) | function | ×2 | ×3 | The task's entries after the cursor `since` (0: from the start), oldest first; `next` is the cursor behind them. | `packages/agent-factory/src/task/task-views.ts:531-538` |
| [`tasksIn`](task/task-views.ts.md#interface-tasksIn) | function | ×2 | ×2 | The tasks of `repo` (every repository's without), only those in the tag group `tag` when given. | `packages/agent-factory/src/task/task-views.ts:561-566` |
| [`testFiles`](task/task-shape.ts.md#interface-testFiles) | function | ×2 | ×2 | The repository paths of the test files `task` names under `kinds`, each once; none for a text task or a `ui` test. | `packages/agent-factory/src/task/task-shape.ts:35-40` |
| [`trackGates`](task/gate-progress.ts.md#interface-trackGates) | function | ×2 | ×2 | Publishes the progress of `gates`, all the gates the landing or proof `id` runs. | `packages/agent-factory/src/task/gate-progress.ts:125-154` |
| [`trackSummaryReads`](task/task-views.ts.md#interface-trackSummaryReads) | function | ×2 | ×2 | What `read` answers. `isComplete`: false when a session it summarized lacks its threads' messages, the engine being… | `packages/agent-factory/src/task/task-views.ts:185-189` |
| [`workspaceLandingGates`](task/gates.ts.md#interface-workspaceLandingGates) | function | ×2 | ×2 | The gates of a workspace's landing: `task_gates` alone with `gates_at_task_merge: false` where the repository has any,… | `packages/agent-factory/src/task/gates.ts:210-213` |
| [`worktreeOfBranch`](task/launch.ts.md#interface-worktreeOfBranch) | function | ×2 | ×4 | The path of the worktree that has `branch` checked out, if any. | `packages/agent-factory/src/task/launch.ts:77-83` |
| [`writeSession`](task/core-test-kit.ts.md#interface-writeSession) | function | ×2 | ×2 |  | `packages/agent-factory/src/task/core-test-kit.ts:248-253` |
| [`ANSWER_FINDINGS_ORDER`](task/state.ts.md#interface-ANSWER_FINDINGS_ORDER) | constant | ×1 | ×1 | What a coder is to do with the review findings it is given. | `packages/agent-factory/src/task/state.ts:457` |
| [`ANSWER_MAX_BYTES`](task/diff-pages.ts.md#interface-ANSWER_MAX_BYTES) | constant | ×1 | ×1 | What one tool answer may hold, with room for the lines around it. | `packages/agent-factory/src/task/diff-pages.ts:13` |
| [`AnswerBlock`](task/diff-pages.ts.md#interface-AnswerBlock) | type | ×1 | ×2 | One of the texts an answer is made of, with the name its reader knows it by. | `packages/agent-factory/src/task/diff-pages.ts:178` |
| [`BROWSER_COMMANDS`](task/review-browser.ts.md#interface-BROWSER_COMMANDS) | constant | ×1 | ×2 |  | `packages/agent-factory/src/task/review-browser.ts:78` |
| [`COMMIT_BODY_MAX_CHARS`](task/commitmsg.ts.md#interface-COMMIT_BODY_MAX_CHARS) | unknown | ×1 | ×1 |  | `packages/agent-factory/src/task/commitmsg.ts:19` |
| [`COMMIT_BODY_MAX_LINES`](task/commitmsg.ts.md#interface-COMMIT_BODY_MAX_LINES) | unknown | ×1 | ×1 |  | `packages/agent-factory/src/task/commitmsg.ts:19` |
| [`COMMIT_TITLE_MAX_CHARS`](task/commitmsg.ts.md#interface-COMMIT_TITLE_MAX_CHARS) | unknown | ×1 | ×1 |  | `packages/agent-factory/src/task/commitmsg.ts:19` |
| [`ChangelogEntry`](task/landing-commit.ts.md#interface-ChangelogEntry) | type | ×1 | ×1 | A changelog entry of a landing; `goal`: the index of the `CleanLanding` goal whose commit it names, absent: the landing… | `packages/agent-factory/src/task/landing-commit.ts:25` |
| [`CoderHandOver`](task/coder-hand-over.ts.md#interface-CoderHandOver) | interface | ×1 | ×2 |  | `packages/agent-factory/src/task/coder-hand-over.ts:86-105` |
| [`CoderHost`](task/coder-inbox.ts.md#interface-CoderHost) | interface | ×1 | ×1 | What the inbox needs of the process that runs the coder. | `packages/agent-factory/src/task/coder-inbox.ts:49-63` |
| [`CoderInbox`](task/coder-inbox.ts.md#interface-CoderInbox) | interface | ×1 | ×1 |  | `packages/agent-factory/src/task/coder-inbox.ts:65-73` |
| [`ContractRef`](task/task-shape.ts.md#interface-ContractRef) | type | ×1 | ×2 | What the task builds against: a contract of the plan, or one fact of it. | `packages/agent-factory/src/task/task-shape.ts:20` |
| [`ContractStamp`](task/tasks.ts.md#interface-ContractStamp) | type | ×1 | ×4 | A contract as a task saw it: the hash of the whole and of each fact (by its path in the store). | `packages/agent-factory/src/task/tasks.ts:62` |
| [`DIFF_STARTS`](task/task-steps.ts.md#interface-DIFF_STARTS) | constant | ×1 | ×1 | Where a task's diff starts: its target branch, or the commit the task started on. | `packages/agent-factory/src/task/task-steps.ts:17` |
| [`DONE_REFUSAL`](task/launch.ts.md#interface-DONE_REFUSAL) | constant | ×1 | ×1 | A done task of a wave takes no message: more work for the wave is `waves.add`; a cancelled one keeps what it did. | `packages/agent-factory/src/task/launch.ts:351` |
| [`ENGINE_REASON_PREFIX`](task/state.ts.md#interface-ENGINE_REASON_PREFIX) | constant | ×1 | ×1 | Starts the reason of a task blocked because it lost the engine. | `packages/agent-factory/src/task/state.ts:36` |
| [`EntryData`](task/state.ts.md#interface-EntryData) | interface | ×1 | ×1 | The data of each `custom` entry the extension writes, by its `customType`. | `packages/agent-factory/src/task/state.ts:192-211` |
| [`EntryDraft`](task/state.ts.md#interface-EntryDraft) | type | ×1 | ×1 |  | `packages/agent-factory/src/task/state.ts:221` |
| [`EntryType`](task/state.ts.md#interface-EntryType) | type | ×1 | ×1 |  | `packages/agent-factory/src/task/state.ts:213` |
| [`FETCH_INTERVAL_MS`](task/thread-task.ts.md#interface-FETCH_INTERVAL_MS) | constant | ×1 | ×2 | How often a runner fetches the coder's messages without any news: the safety net for a missed signal, and the retry of… | `packages/agent-factory/src/task/thread-task.ts:140` |
| [`GateRecord`](task/gates.ts.md#interface-GateRecord) | type | ×1 | ×1 | Whose gate run it is, as its gate fact names it (contract run-facts). With `merges` (a batch) `kind` stays that of the… | `packages/agent-factory/src/task/gates.ts:74` |
| [`GateRequirement`](task/merge.ts.md#interface-GateRequirement) | type | ×1 | ×2 | The gates a merge passes in the queue. | `packages/agent-factory/src/task/merge.ts:57-66` |
| [`HAND_OVER_ASK_TYPE`](task/coder-hand-over.ts.md#interface-HAND_OVER_ASK_TYPE) | constant | ×1 | ×1 | The type of the message that asks a coder for the hand-over its round ended without. | `packages/agent-factory/src/task/coder-hand-over.ts:18` |
| [`IndexedTask`](task/tasks.ts.md#interface-IndexedTask) | type | ×1 | ×7 | A line of the task index: the fields of a record that never change after its first write. | `packages/agent-factory/src/task/tasks.ts:65` |
| [`KEPT_SEVERITY`](task/findings.ts.md#interface-KEPT_SEVERITY) | constant | ×1 | ×2 | The severity of what the factory itself keeps or downgrades: it never rejects. | `packages/agent-factory/src/task/findings.ts:15` |
| [`KILLED_EXIT`](task/state.ts.md#interface-KILLED_EXIT) | constant | ×1 | ×1 | The exit a gate fact holds for a step a signal ended. | `packages/agent-factory/src/task/state.ts:399` |
| [`LandHookEnd`](task/land-hook.ts.md#interface-LandHookEnd) | interface | ×1 | ×2 |  | `packages/agent-factory/src/task/land-hook.ts:63-70` |
| [`LandingCommit`](task/commitmsg.ts.md#interface-LandingCommit) | unknown | ×1 | ×1 |  | `packages/agent-factory/src/task/commitmsg.ts:19` |
| [`LandingGoal`](task/landing-commit.ts.md#interface-LandingGoal) | interface | ×1 | ×1 |  | `packages/agent-factory/src/task/landing-commit.ts:35-39` |
| [`MergeOutcome`](task/merge.ts.md#interface-MergeOutcome) | interface | ×1 | ×1 |  | `packages/agent-factory/src/task/merge.ts:135-138` |
| [`MergedTask`](task/prepare-branch.ts.md#interface-MergedTask) | type | ×1 | ×1 | A task as a merge takes it, also a wave or a plan landing: its agents play no part in a merge. | `packages/agent-factory/src/task/prepare-branch.ts:43` |
| [`MessageRoute`](task/ops.ts.md#interface-MessageRoute) | type | ×1 | ×2 | What a message to the task does, by its state; the host applies it in its own way: | `packages/agent-factory/src/task/ops.ts:233-239` |
| [`NEWS_POLL_MS`](task/thread-task.ts.md#interface-NEWS_POLL_MS) | constant | ×1 | ×1 | How often a runner looks for the task's signal and new inbox lines, which costs no read of the session log. | `packages/agent-factory/src/task/thread-task.ts:136` |
| [`ORCHESTRATOR_NOTICE_TYPE`](task/output-limits.ts.md#interface-ORCHESTRATOR_NOTICE_TYPE) | constant | ×1 | ×1 |  | `packages/agent-factory/src/task/output-limits.ts:32` |
| [`OUTPUT_STOP_TYPE`](task/output-limits.ts.md#interface-OUTPUT_STOP_TYPE) | constant | ×1 | ×1 |  | `packages/agent-factory/src/task/output-limits.ts:29` |
| [`OpResult`](task/ops.ts.md#interface-OpResult) | type | ×1 | ×2 |  | `packages/agent-factory/src/task/ops.ts:72` |
| [`OpsDeps`](task/ops.ts.md#interface-OpsDeps) | interface | ×1 | ×1 | The session state and the Pi capabilities the operations use. | `packages/agent-factory/src/task/ops.ts:95-123` |
| [`PushOutcome`](task/land-hook.ts.md#interface-PushOutcome) | interface | ×1 | ×2 | What a push of a landing or of a plan's central branch did. | `packages/agent-factory/src/task/land-hook.ts:56-61` |
| [`RecordedFinding`](task/findings.ts.md#interface-RecordedFinding) | type | ×1 | ×1 |  | `packages/agent-factory/src/task/findings.ts:12` |
| [`RecordedReview`](task/state.ts.md#interface-RecordedReview) | type | ×1 | ×1 | A review as a task's session holds it: its findings in the form of the release that wrote it. | `packages/agent-factory/src/task/state.ts:93` |
| [`SNAPSHOT_VERSION`](task/state.ts.md#interface-SNAPSHOT_VERSION) | constant | ×1 | ×1 | The shape of `Snapshot` in a cached session summary (`cache/sessions`): a cache of another version is read again. Raise… | `packages/agent-factory/src/task/state.ts:123` |
| [`STATUS_KEY`](task/ops.ts.md#interface-STATUS_KEY) | constant | ×1 | ×1 | Shows what the pipeline does: set while a round, a review or a merge runs. | `packages/agent-factory/src/task/ops.ts:68` |
| [`ScoutRead`](task/task-views.ts.md#interface-ScoutRead) | type | ×1 | ×5 | A scout's view, its own usage (contract runs: null once it began running without a session file), the tokens its… | `packages/agent-factory/src/task/task-views.ts:267` |
| [`SessionEntry`](task/output-limits.ts.md#interface-SessionEntry) | type | ×1 | ×1 |  | `packages/agent-factory/src/task/output-limits.ts:36` |
| [`TAG`](task/core-test-kit.ts.md#interface-TAG) | constant | ×1 | ×1 |  | `packages/agent-factory/src/task/core-test-kit.ts:263` |
| [`TaskBody`](task/task-shape.ts.md#interface-TaskBody) | type | ×1 | ×2 |  | `packages/agent-factory/src/task/task-shape.ts:29` |
| [`TextBody`](task/task-shape.ts.md#interface-TextBody) | type | ×1 | ×1 | A task as one text: the supervisor's, the reviewer's fix, the factory's own (conflict, minors). | `packages/agent-factory/src/task/task-shape.ts:22` |
| [`WhatLands`](task/merge.ts.md#interface-WhatLands) | type | ×1 | ×1 | What a merge puts on the target, as `CentralRules.landsAs` names it. `committed-worktree` commits the worktree as one… | `packages/agent-factory/src/task/merge.ts:46-54` |
| [`answeredReview`](task/findings.ts.md#interface-answeredReview) | function | ×1 | ×1 | A review of a task or wave as published. | `packages/agent-factory/src/task/findings.ts:151-153` |
| [`applyEntry`](task/state.ts.md#interface-applyEntry) | function | ×1 | ×4 |  | `packages/agent-factory/src/task/state.ts:318-321` |
| [`approvedFrom`](task/state.ts.md#interface-approvedFrom) | function | ×1 | ×1 | `approved` is never the reviewer's own claim: it follows from the severities. | `packages/agent-factory/src/task/state.ts:406-408` |
| [`askSupervisor`](task/ops.ts.md#interface-askSupervisor) | function | ×1 | ×1 | The coder's question to its partner: the task rests in `waiting_answer` until it is answered. `message`: its id in the… | `packages/agent-factory/src/task/ops.ts:172-175` |
| [`blockCause`](task/state.ts.md#interface-blockCause) | function | ×1 | ×1 | The cause of a blocked task's stored `reason`; `other` for one no release here writes, or none. | `packages/agent-factory/src/task/state.ts:61-63` |
| [`blocksPage`](task/diff-pages.ts.md#interface-blocksPage) | function | ×1 | ×1 | `textPage` of `blocks` one after the other; the first part of a long answer starts with its size and its largest blocks. | `packages/agent-factory/src/task/diff-pages.ts:191-197` |
| [`boundaryDrafts`](task/output-limits.ts.md#interface-boundaryDrafts) | function | ×1 | ×1 | The messages due at a step boundary of a running agent. `goesOn`: another model request follows anyway. A report is… | `packages/agent-factory/src/task/output-limits.ts:127-134` |
| [`boundarySync`](task/worktree-sync.ts.md#interface-boundarySync) | function | ×1 | ×1 | Merges the mainBranch's tip into the worktree `cwd` of a running coder's `task`; the text the coder must read of it,… | `packages/agent-factory/src/task/worktree-sync.ts:39-46` |
| [`bulletList`](task/state.ts.md#interface-bulletList) | constant | ×1 | ×4 |  | `packages/agent-factory/src/task/state.ts:419` |
| [`cachedSummary`](task/task-views.ts.md#interface-cachedSummary) | function | ×1 | ×1 | What `summarizeEntries` makes of the session's entries (none: of an empty list), run again only when the session… | `packages/agent-factory/src/task/task-views.ts:231-264` |
| [`caseDir`](task/core-test-kit.ts.md#interface-caseDir) | constant | ×1 | ×2 |  | `packages/agent-factory/src/task/core-test-kit.ts:46` |
| [`changelogText`](task/commitmsg.ts.md#interface-changelogText) | function | ×1 | ×1 | The changelog entry of a change committed with `message`: the one written for it, else its body. | `packages/agent-factory/src/task/commitmsg.ts:89-91` |
| [`checkCoderDone`](task/coder-hand-over.ts.md#interface-checkCoderDone) | constant | ×1 | ×1 | Each answered finding is one the task was given or its request names, answered once; a round that ends the work gives… | `packages/agent-factory/src/task/coder-hand-over.ts:56-70` |
| [`checkSubmitVerdict`](task/reviewer.ts.md#interface-checkSubmitVerdict) | constant | ×1 | ×1 | Each finding names its fix, a rejecting one also its failing scenario, each failed UI check its screenshot, and each… | `packages/agent-factory/src/task/reviewer.ts:50-67` |
| [`closeSpan`](task/state.ts.md#interface-closeSpan) | function | ×1 | ×4 | Closes the open span at `at` and counts it for `key`. | `packages/agent-factory/src/task/state.ts:113-115` |
| [`conflictMessage`](task/ops.ts.md#interface-conflictMessage) | function | ×1 | ×2 | The feedback message of a `conflict` round that opens a run. | `packages/agent-factory/src/task/ops.ts:142-144` |
| [`createCoderHandOver`](task/coder-hand-over.ts.md#interface-createCoderHandOver) | function | ×1 | ×1 | The hand-overs of the task in `host`. | `packages/agent-factory/src/task/coder-hand-over.ts:119-208` |
| [`createWorktree`](task/launch.ts.md#interface-createWorktree) | function | ×1 | ×1 | The new worktree's path. A failure removes what the attempt left (a worktree on `name`, the branch `name`) and names… | `packages/agent-factory/src/task/launch.ts:97-115` |
| [`currentTasks`](task/task-views.ts.md#interface-currentTasks) | function | ×1 | ×1 | Those of `records` in the default listing: unfinished, of a wave in `listedWaveIds`, or outside waves and ended within… | `packages/agent-factory/src/task/task-views.ts:544-548` |
| [`diffPage`](task/diff-pages.ts.md#interface-diffPage) | function | ×1 | ×1 | Part `part` (default 1) of the diff, or of its `paths`. Part 1 starts with the changed files; every part but the last… | `packages/agent-factory/src/task/diff-pages.ts:142-158` |
| [`disputedText`](task/findings.ts.md#interface-disputedText) | function | ×1 | ×1 | The disputed findings whole, each with both sides' reasons, for who rules on them. | `packages/agent-factory/src/task/findings.ts:136-139` |
| [`dueOrchestratorNotice`](task/output-limits.ts.md#interface-dueOrchestratorNotice) | function | ×1 | ×1 | The notice an orchestrator is told before its next model request, null when none is due. | `packages/agent-factory/src/task/output-limits.ts:85-89` |
| [`endCancelRequest`](task/tasks.ts.md#interface-endCancelRequest) | function | ×1 | ×2 |  | `packages/agent-factory/src/task/tasks.ts:155-157` |
| [`endRound`](task/ops.ts.md#interface-endRound) | function | ×1 | ×1 | The steps of the round a coder run ended, not aborted, its hand-over recorded in `current`: `stopReason` blocks it as… | `packages/agent-factory/src/task/ops.ts:371-386` |
| [`engineReason`](task/thread-task.ts.md#interface-engineReason) | constant | ×1 | ×1 | The reason of a task blocked because it lost the engine, or the message pools without which its coder cannot ask. | `packages/agent-factory/src/task/thread-task.ts:152` |
| [`fakeRecord`](task/core-test-kit.ts.md#interface-fakeRecord) | function | ×1 | ×1 |  | `packages/agent-factory/src/task/core-test-kit.ts:226-240` |
| [`finishMerge`](task/ops.ts.md#interface-finishMerge) | function | ×1 | ×1 | The merge of a task in `merging`, with the entries it ends in. Started without being awaited, from `agent_settled`… | `packages/agent-factory/src/task/ops.ts:426-446` |
| [`followUpMessages`](task/state.ts.md#interface-followUpMessages) | function | ×1 | ×1 | The user's messages to the task of a session branch after its request, in order: the user `message` entries after the… | `packages/agent-factory/src/task/state.ts:355-375` |
| [`gatesSection`](task/reviewer.ts.md#interface-gatesSection) | function | ×1 | ×1 | The prompt lines on the gates the reviewed state passed (each step's command, time and output tail, which names a test… | `packages/agent-factory/src/task/reviewer.ts:201-206` |
| [`handedOverMessage`](task/commitmsg.ts.md#interface-handedOverMessage) | function | ×1 | ×1 | A handed-over message as it is passed on: its changelog entry normalised like every entry, an empty one dropped. | `packages/agent-factory/src/task/commitmsg.ts:83-86` |
| [`indentedInItem`](task/findings.ts.md#interface-indentedInItem) | function | ×1 | ×1 | Indents the further lines of `text`, so they stay within the Markdown list item it is written into. | `packages/agent-factory/src/task/findings.ts:58-60` |
| [`innerReruns`](task/gates.ts.md#interface-innerReruns) | function | ×1 | ×1 | What the output's last line, its `gate-reruns:` trailer, says the step reran: `flaky` (passed then), `failing` (failed… | `packages/agent-factory/src/task/gates.ts:103-117` |
| [`integrateTarget`](task/prepare-branch.ts.md#interface-integrateTarget) | function | ×1 | ×1 | Brings the target into the branch of `root`; the conflicting files, else null. | `packages/agent-factory/src/task/prepare-branch.ts:166-185` |
| [`isConventionalTitle`](task/commitmsg.ts.md#interface-isConventionalTitle) | function | ×1 | ×1 |  | `packages/agent-factory/src/task/commitmsg.ts:24-26` |
| [`isOutputStopped`](task/output-limits.ts.md#interface-isOutputStopped) | function | ×1 | ×6 | Whether the stop was told in the current round: the agent's tool calls are refused and its round ends blocked. | `packages/agent-factory/src/task/output-limits.ts:96-98` |
| [`isResting`](task/state.ts.md#interface-isResting) | constant | ×1 | ×3 |  | `packages/agent-factory/src/task/state.ts:30` |
| [`isTaskTag`](task/tasks.ts.md#interface-isTaskTag) | function | ×1 | ×1 |  | `packages/agent-factory/src/task/tasks.ts:71-73` |
| [`keepsChangelog`](task/ops.ts.md#interface-keepsChangelog) | function | ×1 | ×1 | Whether the repository of the session's task keeps a changelog. | `packages/agent-factory/src/task/ops.ts:194-196` |
| [`landHooksDir`](task/land-hook.ts.md#interface-landHooksDir) | constant | ×1 | ×1 |  | `packages/agent-factory/src/task/land-hook.ts:92` |
| [`landHooksOf`](task/land-hook.ts.md#interface-landHooksOf) | function | ×1 | ×1 | The hooks `origin` declared, read once: a hook that ends meanwhile cannot be missed by both answers. | `packages/agent-factory/src/task/land-hook.ts:325-336` |
| [`lastActivity`](task/task-views.ts.md#interface-lastActivity) | function | ×1 | ×1 | When the session's agent last did something (epoch ms), null before anything: the last write of a Pi session's file; of… | `packages/agent-factory/src/task/task-views.ts:381-387` |
| [`lockTaskInPi`](task/tasks.ts.md#interface-lockTaskInPi) | function | ×1 | ×1 | `lockTask` for a user's Pi session that works the task itself. Its process may name the session in its arguments, as a… | `packages/agent-factory/src/task/tasks.ts:279-283` |
| [`makeRepo`](task/core-test-kit.ts.md#interface-makeRepo) | function | ×1 | ×1 | A repo on `main` with one commit, `factory.yaml` in it unless `withConfig` is false. | `packages/agent-factory/src/task/core-test-kit.ts:130-139` |
| [`mergeTask`](task/merge.ts.md#interface-mergeTask) | function | ×1 | ×1 |  | `packages/agent-factory/src/task/merge.ts:384-391` |
| [`messageRoundDrafts`](task/pipeline.ts.md#interface-messageRoundDrafts) | function | ×1 | ×1 | The round a queued message gets after round `round` ended. That message starts a coder turn right after the boundary,… | `packages/agent-factory/src/task/pipeline.ts:70-72` |
| [`newTaskSession`](task/ops.ts.md#interface-newTaskSession) | function | ×1 | ×1 |  | `packages/agent-factory/src/task/ops.ts:137-139` |
| [`openCoderInbox`](task/coder-inbox.ts.md#interface-openCoderInbox) | function | ×1 | ×1 | `unsent`: texts of earlier messages the host has taken back from its engine and sends again itself. | `packages/agent-factory/src/task/coder-inbox.ts:76-142` |
| [`outputStopRefusal`](task/output-limits.ts.md#interface-outputStopRefusal) | constant | ×1 | ×1 | Why a tool call after the stop is refused. | `packages/agent-factory/src/task/output-limits.ts:26-27` |
| [`overviewsUpFrom`](task/map-gaps.ts.md#interface-overviewsUpFrom) | function | ×1 | ×1 | `directories` and those above them that have an overview: what rewriting the overviews of `directories` can make stale. | `packages/agent-factory/src/task/map-gaps.ts:111-116` |
| [`ownSubjects`](task/landing-commit.ts.md#interface-ownSubjects) | function | ×1 | ×1 | The subjects of a branch's own commits: `onto..head` oldest first, without merges. | `packages/agent-factory/src/task/landing-commit.ts:42-45` |
| [`pagesWrittenForOtherCode`](task/map-gaps.ts.md#interface-pagesWrittenForOtherCode) | function | ×1 | ×1 | The pages of `stale` whose text shown at `commit` did not fit the code at `base`: it is not the version shown there, or… | `packages/agent-factory/src/task/map-gaps.ts:87-108` |
| [`pushLanded`](task/land-hook.ts.md#interface-pushLanded) | function | ×1 | ×1 | Pushes `commit`, landed on `branch`, to the branch's upstream; null with `push: false`. When other hosts landed… | `packages/agent-factory/src/task/land-hook.ts:254-309` |
| [`pushPlanCentral`](task/land-hook.ts.md#interface-pushPlanCentral) | function | ×1 | ×1 | Pushes `commit` as `refs/heads/&lt;branch>` to the remote of `target`'s upstream; its line is the pushed ref… | `packages/agent-factory/src/task/land-hook.ts:315-322` |
| [`readDiffText`](task/reviewer.ts.md#interface-readDiffText) | function | ×1 | ×1 | `read_diff`'s text of the diff file `json` (`{paths, patch}`): one part of it (`diffPage`), of only `paths` when given. | `packages/agent-factory/src/task/reviewer.ts:29-33` |
| [`readFindings`](task/findings.ts.md#interface-readFindings) | function | ×1 | ×2 | Reads the findings recorded for a review's `round`. An older one gets the same id from every log that holds it. | `packages/agent-factory/src/task/findings.ts:29-42` |
| [`readSeverityCounts`](task/findings.ts.md#interface-readSeverityCounts) | function | ×1 | ×1 | Counts by severity as an ended wave's figures recorded them, under today's names. | `packages/agent-factory/src/task/findings.ts:45-48` |
| [`record`](task/ops.ts.md#interface-record) | function | ×1 | ×1 | Appends an entry and keeps the snapshot in step with it. | `packages/agent-factory/src/task/ops.ts:147-150` |
| [`recordAnswerWait`](task/coder-inbox.ts.md#interface-recordAnswerWait) | function | ×1 | ×1 | Records how long a wave's task waited for the answer that ends its pause now; spans are a wave's figures, a lone task… | `packages/agent-factory/src/task/coder-inbox.ts:153-156` |
| [`recordOf`](task/core-test-kit.ts.md#interface-recordOf) | function | ×1 | ×1 | The record of a started task. | `packages/agent-factory/src/task/core-test-kit.ts:176-180` |
| [`refreshTarget`](task/upstream.ts.md#interface-refreshTarget) | function | ×1 | ×1 | `MergeInput.refreshTarget` for a landing on `branch`: only fast-forwards it. A problem is logged only, the landing goes… | `packages/agent-factory/src/task/upstream.ts:138-143` |
| [`rejectingText`](task/findings.ts.md#interface-rejectingText) | function | ×1 | ×1 | The findings that reject, each whole; one the reviewer kept open (`earlier`) or a ruling upheld says why. | `packages/agent-factory/src/task/findings.ts:126-133` |
| [`requestCancel`](task/tasks.ts.md#interface-requestCancel) | function | ×1 | ×1 | Records that the task is to be cancelled, until `endCancelRequest`. | `packages/agent-factory/src/task/tasks.ts:147-149` |
| [`requireConventionalTitle`](task/commitmsg.ts.md#interface-requireConventionalTitle) | function | ×1 | ×1 | Refuses a wave or task title that is no conventional commit subject; `what` names it in the refusal. | `packages/agent-factory/src/task/commitmsg.ts:29-31` |
| [`requireRunnerStarted`](task/launch.ts.md#interface-requireRunnerStarted) | function | ×1 | ×1 | After a command that starts the task's runner: waits until the session has more than `statesBefore` `factory-state`… | `packages/agent-factory/src/task/launch.ts:305-317` |
| [`rests`](task/task-views.ts.md#interface-rests) | function | ×1 | ×1 | No runner lives and nothing moves the task on by itself: its state is a resting one, or it is interrupted. A task… | `packages/agent-factory/src/task/task-views.ts:432-434` |
| [`resumeAnswered`](task/ops.ts.md#interface-resumeAnswered) | function | ×1 | ×1 | The message that answers the open question: the coder continues the same round. Unlike `startRun` it opens no round… | `packages/agent-factory/src/task/ops.ts:181-184` |
| [`resumeTask`](task/ops.ts.md#interface-resumeTask) | function | ×1 | ×1 | A task the session went down under: a merge that landed is recorded, anything else ends `blocked`/`interrupted`. A… | `packages/agent-factory/src/task/ops.ts:537-553` |
| [`routeMessage`](task/ops.ts.md#interface-routeMessage) | function | ×1 | ×2 | Routes a message to the task `current`; the one place that decides it for both coder hosts. `waveId` is asked only for… | `packages/agent-factory/src/task/ops.ts:245-256` |
| [`runReviewBrowser`](task/review-browser.ts.md#interface-runReviewBrowser) | function | ×1 | ×1 | Runs a reviewer's browser call on the preview; refused before agent-browser runs when it would leave it. | `packages/agent-factory/src/task/review-browser.ts:231-267` |
| [`runTaskVerb`](task/ops.ts.md#interface-runTaskVerb) | function | ×1 | ×1 | A `/factory` task verb (`args` without `/factory`): start, init, retry, cancel, reviewed. | `packages/agent-factory/src/task/ops.ts:407-419` |
| [`runnerHolding`](task/core-test-kit.ts.md#interface-runnerHolding) | function | ×1 | ×2 | Starts a runner stand-in with `id` among its arguments and hands it the `lock`, as a poke or `sendCommand` does:… | `packages/agent-factory/src/task/core-test-kit.ts:160-165` |
| [`runnerStartFailure`](task/launch.ts.md#interface-runnerStartFailure) | function | ×1 | ×2 | A runner of `what` that did not start from the factory root `root`: `reason`, else the error its latest start logged at… | `packages/agent-factory/src/task/launch.ts:295-298` |
| [`scratch`](task/core-test-kit.ts.md#interface-scratch) | constant | ×1 | ×1 |  | `packages/agent-factory/src/task/core-test-kit.ts:43` |
| [`sendCommand`](task/launch.ts.md#interface-sendCommand) | function | ×1 | ×1 | Starts `bun runner.ts` of the task's factory root (`taskFactoryRoot`) for `message` (`startLoggedRunner`), output… | `packages/agent-factory/src/task/launch.ts:325-342` |
| [`sendToRestingTask`](task/task-steps.ts.md#interface-sendToRestingTask) | function | ×1 | ×1 | A command for a task at rest goes through a new runner; the last one must have ended first. | `packages/agent-factory/src/task/task-steps.ts:52-55` |
| [`setMachine`](task/core-test-kit.ts.md#interface-setMachine) | function | ×1 | ×1 | Points this process and what it starts to a machine file in `dir` that holds `settings`, with `TEST_FOLDERS` pi-slots… | `packages/agent-factory/src/task/core-test-kit.ts:53-56` |
| [`settleRun`](task/ops.ts.md#interface-settleRun) | function | ×1 | ×2 | Rests the task after its coder run ended for good: `ended` is the state the run's round steps left (undefined: none ran… | `packages/agent-factory/src/task/ops.ts:393-404` |
| [`stackCommit`](task/launch.ts.md#interface-stackCommit) | function | ×1 | ×1 | One commit on the tip of `branch` holding every passed change (`base` commit -> `tree`) merged in, in order, each by a… | `packages/agent-factory/src/task/launch.ts:134-143` |
| [`staleMapPages`](task/map-gaps.ts.md#interface-staleMapPages) | function | ×1 | ×1 | The overviews and notes the change of `paths` leaves stale in the map of `repositoryDir` at `options.commit`. | `packages/agent-factory/src/task/map-gaps.ts:125-136` |
| [`startLandHook`](task/land-hook.ts.md#interface-startLandHook) | function | ×1 | ×1 | Starts the detached runner of `hook` in its repository with `env` plus `landHookEnv`, once per landing. Nothing to run… | `packages/agent-factory/src/task/land-hook.ts:140-151` |
| [`startLoggedRunner`](task/launch.ts.md#interface-startLoggedRunner) | function | ×1 | ×1 | `startRunner` with this start's output under a heading of its own in the log. | `packages/agent-factory/src/task/launch.ts:277-285` |
| [`startPlanStore`](task/core-test-kit.ts.md#interface-startPlanStore) | function | ×1 | ×1 | A plan store of `repo` (its own brainstorm) as the approval creates it, without its plan record. | `packages/agent-factory/src/task/core-test-kit.ts:282-284` |
| [`startRun`](task/ops.ts.md#interface-startRun) | function | ×1 | ×2 |  | `packages/agent-factory/src/task/ops.ts:160-166` |
| [`stateDraft`](task/state.ts.md#interface-stateDraft) | function | ×1 | ×2 |  | `packages/agent-factory/src/task/state.ts:385-387` |
| [`stateEntry`](task/core-test-kit.ts.md#interface-stateEntry) | constant | ×1 | ×2 | The state entry of a written session: `gates` is why a started task is left `blocked`. | `packages/agent-factory/src/task/core-test-kit.ts:183` |
| [`stepEntry`](task/output-limits.ts.md#interface-stepEntry) | function | ×1 | ×1 | An assistant message of one step of a thread's run, as the spans count it. | `packages/agent-factory/src/task/output-limits.ts:75-78` |
| [`storedHandOver`](task/hand-over-text.ts.md#interface-storedHandOver) | function | ×1 | ×1 | The hand-over a session entry holds, null for any other entry. | `packages/agent-factory/src/task/hand-over-text.ts:12-15` |
| [`syncDraft`](task/worktree-sync.ts.md#interface-syncDraft) | constant | ×1 | ×1 | The message that carries `content`, what the coder must read of a sync. | `packages/agent-factory/src/task/worktree-sync.ts:29` |
| [`takeCoderHandOver`](task/coder-hand-over.ts.md#interface-takeCoderHandOver) | function | ×1 | ×2 | Takes what a coder in its own Pi hands over, which has no tool server. | `packages/agent-factory/src/task/coder-hand-over.ts:73-75` |
| [`takesUp`](task/coder-messages.ts.md#interface-takesUp) | function | ×1 | ×1 | Whether `message` waiting for the coder of a task AT REST starts a run now. | `packages/agent-factory/src/task/coder-messages.ts:20-28` |
| [`taskByIdOrPrefix`](task/tasks.ts.md#interface-taskByIdOrPrefix) | function | ×1 | ×1 | The record of the task whose id is `id` or starts with it, reading only the records that match; errors as `byId`. | `packages/agent-factory/src/task/tasks.ts:242-245` |
| [`taskChangedPath`](task/tasks.ts.md#interface-taskChangedPath) | function | ×1 | ×2 | Rewritten empty after every entry of the task's log that tells its news (`signalTaskChanged`). | `packages/agent-factory/src/task/tasks.ts:126-128` |
| [`taskDiff`](task/task-steps.ts.md#interface-taskDiff) | function | ×1 | ×3 | `tasks.diff`: the task's patch, its paths and its files' counts. | `packages/agent-factory/src/task/task-steps.ts:26-40` |
| [`taskFiles`](task/ops.ts.md#interface-taskFiles) | function | ×1 | ×1 | The rules of the current run, read once per run from the task's base. | `packages/agent-factory/src/task/ops.ts:187-191` |
| [`taskLogPath`](task/tasks.ts.md#interface-taskLogPath) | function | ×1 | ×1 | Where the detached runner of a task writes its stdout and stderr. | `packages/agent-factory/src/task/tasks.ts:107-109` |
| [`taskSpan`](task/task-views.ts.md#interface-taskSpan) | function | ×1 | ×1 | From its launch to its last state entry while it rests (done, cancelled or blocked, not interrupted), else open. | `packages/agent-factory/src/task/task-views.ts:300-303` |
| [`taskStart`](task/tasks.ts.md#interface-taskStart) | function | ×1 | ×1 | The task's `/factory start ...` command from `&lt;id>.start`, sent again by a retry of a task without a state; an empty… | `packages/agent-factory/src/task/tasks.ts:193-198` |
| [`tasksStartingWith`](task/tasks.ts.md#interface-tasksStartingWith) | function | ×1 | ×1 | The records of the tasks whose id is `prefix` or starts with it, oldest first; a full id reads its record alone. | `packages/agent-factory/src/task/tasks.ts:248-251` |
| [`textPage`](task/diff-pages.ts.md#interface-textPage) | function | ×1 | ×1 | Part `part` (default 1) of `text`, cut at its lines; a text that fits is answered as it is. `invalid` for a part it… | `packages/agent-factory/src/task/diff-pages.ts:173-175` |
| [`worktreeRefusal`](task/worktree-sync.ts.md#interface-worktreeRefusal) | function | ×1 | ×1 | Why the call of `tool` with `input` must not run: it writes outside the worktree `cwd`; null when it may. | `packages/agent-factory/src/task/worktree-sync.ts:126-131` |
| [`worktreeSection`](task/ops.ts.md#interface-worktreeSection) | function | ×1 | ×1 | The task worktree section of the coder's context: where its work goes. | `packages/agent-factory/src/task/ops.ts:132-135` |

**`TaskRecord`** · `packages/agent-factory/src/task/tasks.ts:28-59` · interface · ×22 files · ×76 uses

```ts
export interface TaskRecord
```

**`RunnerEnv`** · `packages/agent-factory/src/task/launch.ts:46` · re-export · ×15 files · ×43 uses

Defined in [`packages/agent-factory/src/base/spawn.ts`](base/spawn.ts.md#interface-RunnerEnv)

**`isFinal`** · `packages/agent-factory/src/task/state.ts:32` · constant · ×15 files · ×17 uses

```ts
export const isFinal
```

**`tasksWithIds`** · `packages/agent-factory/src/task/tasks.ts:219-221` · function · ×13 files · ×15 uses

```ts
export async function tasksWithIds(ids: readonly string[]): Promise<Map<string, TaskRecord>>
```

The records of the tasks `ids` by id, oldest first, reading no other; a missing or invalid one is left out.

**`readTask`** · `packages/agent-factory/src/task/tasks.ts:164-174` · function · ×9 files · ×14 uses

```ts
export async function readTask(id: string): Promise<TaskRecord>
```

The record in `<id>.json`. Throws an `Error` naming the file when `id` is no task id or the file is invalid.

**`localBranchExists`** · `packages/agent-factory/src/task/launch.ts:48-51` · function · ×8 files · ×16 uses

```ts
export async function localBranchExists(repo: string, branch: string): Promise<boolean>
```

**`sessionSummary`** · `packages/agent-factory/src/task/task-views.ts:192-194` · function · ×7 files · ×7 uses

```ts
export async function sessionSummary(session: AgentSession): Promise<SessionSummary>
```

The summary of the session (none: empty), from `cachedSummary`.

**`listTasks`** · `packages/agent-factory/src/task/tasks.ts:213-216` · function · ×5 files · ×5 uses

```ts
export async function listTasks(repo?: string): Promise<TaskRecord[]>
```

Every task, oldest first; only those of `repo` when given. Reads every record: with the ids known, use `tasksWithIds`, to choose them by origin, wave, repo or tag `indexedTasks`.

**`readScouts`** · `packages/agent-factory/src/task/task-views.ts:270-284` · function · ×5 files · ×6 uses

```ts
export async function readScouts(caller: AgentCaller): Promise<ScoutRead[]>
```

The scouts started for `caller`, oldest first; their sessions from the caller's agent records.

**`readStoredTask`** · `packages/agent-factory/src/task/tasks.ts:177-185` · function · ×5 files · ×8 uses

```ts
export async function readStoredTask(id: string): Promise<TaskRecord | null>
```

The task's record; null only when none is stored. Any other failure throws as `readTask`.

**`requireTarget`** · `packages/agent-factory/src/task/launch.ts:54-59` · function · ×5 files · ×5 uses

```ts
export async function requireTarget(repo: string, branch: string): Promise<void>
```

Refuses a `branch` that does not exist in `repo` or holds no committed `factory.yaml`.

**`CommitMessage`** · `packages/agent-factory/src/task/commitmsg.ts:19` · unknown · ×4 files · ×8 uses

**`lastFactoryState`** · `packages/agent-factory/src/task/session-inbox.ts:31-34` · function · ×4 files · ×4 uses

```ts
export async function lastFactoryState(sessionDir: string, sessionId: string): Promise<StateData | undefined>
```

The data of the last `factory-state` entry of the session file, `undefined` before the first.

**`liveRunners`** · `packages/agent-factory/src/task/launch.ts:436-439` · function · ×4 files · ×4 uses

```ts
export async function liveRunners(record: Pick<TaskRecord, "id" | "sessionId">): Promise<number[]>
```

The task's live runner: the holder of its lock (`lockRunner`), named by the task's session id, but no user's Pi; as a list.

**`messageTask`** · `packages/agent-factory/src/task/launch.ts:366-428` · function · ×4 files · ×4 uses

```ts
export async function messageTask(record: TaskRecord, text: string, env?: RunnerEnv): Promise<void>
```

The text `text` for the task's coder, past its message pool. A live runner holds the task: one line in its inbox, which it gives the coder's
thread. A runner that closed its run before the line came ends without sending it, so this waits until the
line is sent or the runner is gone, and then delivers it itself. With no runner (at rest, interrupted, or ended with
lines unsent): takes the task lock and starts a runner with `env` and the first unsent inbox line as its prompt, else
`text`, the lock handed to it; that runner sends the lines after it. While the task merges the runner sends nothing,
so a line already in the inbox is left there and the call returns. Refuses
(`refused`, one sentence) while the task merges (line not yet appended), before it has a state, or when it is final
(a line appended meanwhile is taken back), a `busy` FactoryError while another holds its lock; a line already
appended is never refused, it goes with the next runner. A done task outside a wave is not final here: it runs again.

**`requireCommitTitle`** · `packages/agent-factory/src/task/commitmsg.ts:44-46` · function · ×4 files · ×4 uses

```ts
export function requireCommitTitle(what: string, title: string): void
```

Throws `invalid`; `what` names the field.

**`saveDeadTaskWork`** · `packages/agent-factory/src/task/prepare-branch.ts:113-126` · function · ×4 files · ×4 uses

```ts
export async function saveDeadTaskWork(slot: PiSlot, deadHolder: SlotOwner): Promise<void>
```

Saves a dead task holder's work before the pool resets or removes its folder: committed on its branch (contract
task-branch), or kept under a ref (`keepUnsavedWork`) when there is a reason not to commit. Throws, so the folder is
kept, when the commit or the keeping fails.

**`taskLockPath`** · `packages/agent-factory/src/task/tasks.ts:111-113` · function · ×4 files · ×6 uses

```ts
export function taskLockPath(id: string): string
```

**`taskMarkdown`** · `packages/agent-factory/src/task/task-shape.ts:78-88` · function · ×4 files · ×7 uses

```ts
export function taskMarkdown(task: TaskBody & { files?: readonly string[] }): string
```

The task's text as markdown: what its coder, its reviewer and every view read.

**`writeTask`** · `packages/agent-factory/src/task/tasks.ts:159-161` · function · ×4 files · ×9 uses

```ts
export async function writeTask(record: TaskRecord): Promise<void>
```

**`INFRA_EXIT`** · `packages/agent-factory/src/task/state.ts:397` · constant · ×3 files · ×3 uses

```ts
export const INFRA_EXIT
```

Exit code of a hook or gate whose environment is broken (missing packages, tools, services): not the coder's to fix.

**`LaunchInput`** · `packages/agent-factory/src/task/launch.ts:145-190` · interface · ×3 files · ×3 uses

```ts
export interface LaunchInput
```

**`MergeIntentData`** · `packages/agent-factory/src/task/state.ts:99-104` · interface · ×3 files · ×5 uses

```ts
export interface MergeIntentData
```

Written right before the step of a merge that cannot be undone, so a session that dies during it can tell on resume
whether the merge landed: `commit` is the commit the main branch moves to, `before` where it was.

**`MergeResult`** · `packages/agent-factory/src/task/merge.ts:127-133` · type · ×3 files · ×3 uses

```ts
export type MergeResult
```

How a merge ended. `merged`: the main branch is at the task's commit (`merge.ok`). `failed`: nothing was merged, the
`factory-merge` data says why. `conflict`: bringing the main branch in (`integrateTarget`) conflicted on `files` and was aborted.
`gate_failed`: a merge gate failed on the rebased branch. `dirty`: the worktree of a branch landed as it is held more
than HEAD's tree before its merge, or its tracked files differ from HEAD after its merge gates, which then passed on a
tree the target would not get. Nothing was merged after any of these. A `failed` move that collided with the target
checkout's uncommitted changes names their files (`checkoutCollides`); that checkout is as it was. One whose target
moved on each attempt is marked `movedEveryAttempt`. `conflict_markers`: the change's added lines hold a merge's
conflict markers in `files`.

**`OUTPUT_LIMIT_REASON`** · `packages/agent-factory/src/task/output-limits.ts:22` · constant · ×3 files · ×4 uses

```ts
export const OUTPUT_LIMIT_REASON
```

The reason a task rests `blocked` with after its stop.

**`SessionSummary`** · `packages/agent-factory/src/task/task-views.ts:46-75` · interface · ×3 files · ×5 uses

```ts
export interface SessionSummary
```

What a task's session file says (`sessionSummary`): a function of its content only. `usage` unrounded.

**`Spent`** · `packages/agent-factory/src/task/state.ts:110` · type · ×3 files · ×4 uses

```ts
export type Spent<K extends string>
```

Wall time by key of the closed spans (ms); `since`: when the open span began. Computed while folding, never stored.
A task's gate time moves from the state it ran in to `gates`.

**`TaskLook`** · `packages/agent-factory/src/task/task-views.ts:312` · type · ×3 files · ×10 uses

```ts
export type TaskLook
```

What `taskLook` answers.

**`answeredFinding`** · `packages/agent-factory/src/task/findings.ts:146-148` · function · ×3 files · ×3 uses

```ts
export function answeredFinding(finding: Finding): AnsweredFinding
```

**`deleteTask`** · `packages/agent-factory/src/task/launch.ts:472-481` · function · ×3 files · ×3 uses

```ts
export async function deleteTask(record: TaskRecord): Promise<void>
```

Removes the task's own branch (through git), its record,
its runner log, its lock and its inbox. The session file stays.

**`failingTests`** · `packages/agent-factory/src/task/gates.ts:129-140` · function · ×3 files · ×3 uses

```ts
export function failingTests(output: string, limit = MAX_NAMES): string[]
```

The failing test names in a run's output, at most `limit`, in order and without repeats.

**`findingText`** · `packages/agent-factory/src/task/findings.ts:63-66` · function · ×3 files · ×3 uses

```ts
export function findingText(finding: Finding): string
```

The whole finding as a Markdown list item with its id, for the agent that fixes it, rules on it or reviews again.

**`indexedTasks`** · `packages/agent-factory/src/task/tasks.ts:224-234` · function · ×3 files · ×4 uses

```ts
export async function indexedTasks(): Promise<IndexedTask[]>
```

Every task's index line, in no order; reads only the records the index lacks, and adds them to it. An invalid record is left out.

**`isEngineBlock`** · `packages/agent-factory/src/task/state.ts:38-40` · function · ×3 files · ×3 uses

```ts
export function isEngineBlock(task: { state: State | null; reason: string | null; running: boolean }): boolean
```

**`minorFindings`** · `packages/agent-factory/src/task/state.ts:84-90` · function · ×3 files · ×3 uses

```ts
export function minorFindings(round: number, recorded: readonly RecordedFinding[]): MinorFinding[]
```

The findings of a review's `round` that never start a fix round, as published.

**`newFindings`** · `packages/agent-factory/src/task/findings.ts:142-144` · function · ×3 files · ×5 uses

```ts
export function newFindings({ findings, earlier = [] }: { findings: readonly Finding[]; earlier?: readonly EarlierFinding[] }): Finding[]
```

What a review found itself: its findings without those carried over, which its `earlier` names.

**`refusal`** · `packages/agent-factory/src/task/task-views.ts:397-426` · function · ×3 files · ×3 uses

```ts
export function refusal(view: Omit<TaskView, "actions">, action: TaskActionName, wave: TaskWave): FactoryError | null
```

Why the task refuses `action`, null when it takes it: the one check of each task action, which its handler throws and
`TaskView.actions` lists. `wave`: what it reads of its wave. A task of a wave that no longer starts tasks takes
no more work but the answer to its question (invariant 2): from its review on, the gates and the reviewer have seen the
wave's central branch, and a commit of the task would reach it unseen (or, once merged, be lost). A done task its wave still
counts on (neither merged, cancelled nor removed) is not removed: removed, it would count as cancelled and strand the
tasks waiting for it; `waves.remove` removes it with its wave (`wave` null).

**`requireLandingCommit`** · `packages/agent-factory/src/task/commitmsg.ts:70-75` · function · ×3 files · ×3 uses

```ts
export function requireLandingCommit(where: string, { title, body }: LandingCommit): void
```

Throws `invalid` for a goal's or plan's message a commit may not carry; `where` names the field, e.g. `commit`.

**`runGates`** · `packages/agent-factory/src/task/gates.ts:197-207` · function · ×3 files · ×3 uses

```ts
export async function runGates(list: readonly string[][], tree: GateTree): Promise<GateRun>
```

Runs the gates of `list` on `tree` up to the first failing one; a run with a step leaves its gate fact.

**`selectionText`** · `packages/agent-factory/src/task/gates.ts:59-61` · function · ×3 files · ×3 uses

```ts
export function selectionText(selection: TestSelection): string
```

A selection for reading: `12/103` or `all: <reason>`.

**`tagInGroup`** · `packages/agent-factory/src/task/tasks.ts:76-78` · function · ×3 files · ×3 uses

```ts
export function tagInGroup(tag: string, group: string): boolean
```

Whether `tag` is `group` or lies under it: `a` holds `a/b`, not `ab`.

**`taskLook`** · `packages/agent-factory/src/task/task-views.ts:319-375` · function · ×3 files · ×6 uses

```ts
export async function taskLook(record: TaskRecord, wave: TaskWave): Promise<TaskLook>
```

The task as clients see it, its coder's own usage (no reviews, no scouts; null: unknown, its session file missing
while no runner starts it), its wall time by state and its scouts.
`wave`: what it reads of its wave (`TaskWave`).

**`tasksDir`** · `packages/agent-factory/src/task/tasks.ts:90-92` · function · ×3 files · ×4 uses

```ts
export function tasksDir(): string
```

**`CHANGELOG_FORMAT`** · `packages/agent-factory/src/task/commitmsg.ts:19` · unknown · ×2 files · ×3 uses

**`CONFLICT_TASKS`** · `packages/agent-factory/src/task/state.ts:394` · constant · ×2 files · ×2 uses

```ts
export const CONFLICT_TASKS
```

How many conflict rounds in a row a task gets, and conflict tasks (`conflict-<n>`) a wave; the next conflict blocks it.

**`CleanLanding`** · `packages/agent-factory/src/task/landing-commit.ts:28-33` · interface · ×2 files · ×2 uses

```ts
export interface CleanLanding
```

How a branch lands with a clean history (contract landed-history): the target shows a commit per goal and the landing's own.

**`FailedGateRun`** · `packages/agent-factory/src/task/merge.ts:115` · type · ×2 files · ×2 uses

```ts
export type FailedGateRun
```

The gate run of a failed merge gate: its `failing` step is set.

**`GateTracker`** · `packages/agent-factory/src/task/gate-progress.ts:115-122` · interface · ×2 files · ×3 uses

```ts
export interface GateTracker
```

**`GateTree`** · `packages/agent-factory/src/task/gates.ts:76-94` · interface · ×2 files · ×2 uses

```ts
export interface GateTree
```

**`RUNNER_START_WAIT_MS`** · `packages/agent-factory/src/task/launch.ts:44` · constant · ×2 files · ×2 uses

```ts
export const RUNNER_START_WAIT_MS
```

How long a start, or a retry of an interrupted task, waits for its runner to write a state or end; a wave's start for its runner to look at it.

**`ReviewerRun`** · `packages/agent-factory/src/task/reviewer.ts:102-121` · interface · ×2 files · ×4 uses

```ts
export interface ReviewerRun
```

**`Snapshot`** · `packages/agent-factory/src/task/state.ts:126-181` · interface · ×2 files · ×3 uses

```ts
export interface Snapshot
```

What the extension knows about its task: rebuilt from the session's entries, updated with every entry it writes.

**`StructuredBody`** · `packages/agent-factory/src/task/task-shape.ts:24-28` · type · ×2 files · ×2 uses

```ts
export type StructuredBody
```

A task as fields, as stored: every list present.

**`TASK_BODY_PROPERTIES`** · `packages/agent-factory/src/task/task-shape.ts:93-112` · constant · ×2 files · ×2 uses

```ts
export const TASK_BODY_PROPERTIES
```

pi-schema properties of a task's body, shared by every action and tool that writes a task.

**`TASK_ENTRY`** · `packages/agent-factory/src/task/core-test-kit.ts:246` · constant · ×2 files · ×3 uses

```ts
export const TASK_ENTRY
```

**`Task`** · `packages/agent-factory/src/task/state.ts:78-81` · interface · ×2 files · ×2 uses

```ts
export interface Task extends StartPayload, TaskData
```

**`TaskWave`** · `packages/agent-factory/src/task/task-views.ts:43` · type · ×2 files · ×4 uses

```ts
export type TaskWave
```

What a task's view reads of its wave, read by its caller (the wave tier's `taskWave`): null outside one, `removed`
when its wave is gone. `isFinal`: the stage is one the wave rests in for good. `startsTasks`: the wave starts and runs
tasks at its stage.

**`VERDICT_ENDING`** · `packages/agent-factory/src/task/reviewer.ts:100` · constant · ×2 files · ×3 uses

```ts
export const VERDICT_ENDING
```

The line of a review's prompt that names the tool which ends it.

**`agreedCommitMessage`** · `packages/agent-factory/src/task/commitmsg.ts:118-127` · function · ×2 files · ×3 uses

```ts
export function agreedCommitMessage(text: string): CommitMessage
```

The message of a workspace's landing: a title of any form, then optionally a blank line and a body of any form. Trailing
whitespace is dropped, the rest stays as given. Refused as `invalid` when a commit could not carry it as it is.

**`checkTaskBody`** · `packages/agent-factory/src/task/task-shape.ts:52-66` · function · ×2 files · ×2 uses

```ts
export function checkTaskBody(raw: Record<string, unknown>, where: string): TaskBody
```

The body in `raw`, whose fields have the shapes of `TASK_BODY_PROPERTIES` (an action's schema checked them, or the
factory built them); `where` starts every error (e.g. "tasks[0]").

**`commitText`** · `packages/agent-factory/src/task/commitmsg.ts:130-132` · function · ×2 files · ×2 uses

```ts
export function commitText(message: CommitMessage): string
```

The message as `git commit -m` takes it.

**`droppedWork`** · `packages/agent-factory/src/task/task-steps.ts:66-75` · function · ×2 files · ×3 uses

```ts
export async function droppedWork(record: TaskRecord, force: boolean, landed = false): Promise<string | null>
```

What removing the task would drop; refused (detail `force`) without `force` when that is anything. `landed`: its
commits are merged whatever its branch holds (a done task of a merged wave: squashed or rebased, they are copies there).

**`earlierFindingsSection`** · `packages/agent-factory/src/task/findings.ts:97-117` · function · ×2 files · ×2 uses

```ts
export function earlierFindingsSection(earlier: readonly FindingToSettle[]): string[]
```

The prompt lines on the earlier findings a review is told of: those it has to settle, then those closed by a ruling.

**`findingIdFaults`** · `packages/agent-factory/src/task/findings.ts:69-79` · function · ×2 files · ×2 uses

```ts
export function findingIdFaults(field: string, named: readonly string[], due: readonly string[]): string[]
```

What is wrong with the ids `named` in `field` of a hand-over, where each of `due` has to be named exactly once.

**`gateStepPassed`** · `packages/agent-factory/src/task/gates.ts:249-251` · function · ×2 files · ×4 uses

```ts
export function gateStepPassed(step: GateStep): boolean
```

Whether a gate step passed: exit 0, not killed.

**`isCancelRequested`** · `packages/agent-factory/src/task/tasks.ts:151-153` · function · ×2 files · ×4 uses

```ts
export function isCancelRequested(id: string): boolean
```

**`isHeldByPi`** · `packages/agent-factory/src/task/tasks.ts:304-306` · function · ×2 files · ×2 uses

```ts
export async function isHeldByPi(id: string): Promise<boolean>
```

Whether a user's Pi session holds the task's lock (`lockTaskInPi`): it works the task, and there is no runner. The mark
a crashed Pi left is of a process that does not hold the lock.

**`keepReviewedTree`** · `packages/agent-factory/src/task/reviewer.ts:139-143` · function · ×2 files · ×2 uses

```ts
export async function keepReviewedTree(exec: Exec, repo: string, revision: string): Promise<string>
```

Keeps the tree of `revision` in git for good, by `refs/factory/reviewed/<tree>`; answers its id.

**`launchTask`** · `packages/agent-factory/src/task/launch.ts:192-271` · function · ×2 files · ×2 uses

```ts
export async function launchTask(input: LaunchInput): Promise<TaskRecord>
```

**`lockTask`** · `packages/agent-factory/src/task/tasks.ts:271-273` · function · ×2 files · ×3 uses

```ts
export async function lockTask(id: string): Promise<void>
```

Takes the task's lock for this process. Throws a `busy` FactoryError of one sentence while a live process holds it.

**`messageText`** · `packages/agent-factory/src/task/state.ts:340-342` · function · ×2 files · ×5 uses

```ts
export function messageText(message: { content?: unknown }): string
```

The text of a message's content (`contentText`).

**`needsAttention`** · `packages/agent-factory/src/task/task-views.ts:437-439` · function · ×2 files · ×2 uses

```ts
export function needsAttention(view: TaskView): boolean
```

It rests and waits for someone: every resting state but `done`.

**`playedSettlements`** · `packages/agent-factory/src/task/core-test-kit.ts:194-198` · function · ×2 files · ×2 uses

```ts
export function playedSettlements(prompt: string, isSettled = true): EarlierFinding[]
```

What a played reviewer says of the earlier findings its `prompt` lists for settling: each is settled, or none (`isSettled` false).

**`readFactoryStates`** · `packages/agent-factory/src/task/session-inbox.ts:15-18` · function · ×2 files · ×2 uses

```ts
export async function readFactoryStates(sessionDir: string, sessionId: string): Promise<{ count: number; last: StateData | undefined }>
```

The `factory-state` entries of the session file so far: how many, and the data of the last one.

**`rebuild`** · `packages/agent-factory/src/task/state.ts:324-332` · function · ×2 files · ×3 uses

```ts
export function rebuild(entries: Iterable<{ type?: unknown }>): Snapshot | undefined
```

The task of a session branch, or undefined when the branch holds no `factory-task` entry. Unknown `factory-*` entries are skipped.

**`reviewDiffFile`** · `packages/agent-factory/src/task/reviewer.ts:136` · constant · ×2 files · ×2 uses

```ts
export const reviewDiffFile
```

Where `runReviewer` keeps the diff it served.

**`reviewVerdictFrom`** · `packages/agent-factory/src/task/state.ts:411-414` · function · ×2 files · ×2 uses

```ts
export function reviewVerdictFrom(status: ReviewStatus, findings: readonly Finding[]): "approved" | "rejected" | "failed"
```

The verdict a review log records for a run: one that did not end `ok` judged nothing.

**`runReviewer`** · `packages/agent-factory/src/task/reviewer.ts:146-176` · function · ×2 files · ×2 uses

```ts
export async function runReviewer(input: ReviewerLaunch): Promise<ReviewerRun>
```

One run of a reviewer child: the diff behind `read_diff`, the verdict what it hands over.

**`scoutLastFacts`** · `packages/agent-factory/src/task/task-views.ts:287-289` · function · ×2 files · ×2 uses

```ts
export function scoutLastFacts(scouts: readonly ScoutRead[]): [string, string][]
```

The end of each scout that ended, by agent handle.

**`sessionTask`** · `packages/agent-factory/src/task/tasks.ts:254-256` · function · ×2 files · ×2 uses

```ts
export async function sessionTask(sessionId: string): Promise<TaskRecord | undefined>
```

The record of the task whose Pi session is `sessionId`. Reads every record: for a user's own Pi, which knows no task id; else `readTask`.

**`signalTaskChanged`** · `packages/agent-factory/src/task/tasks.ts:134-140` · function · ×2 files · ×3 uses

```ts
export function signalTaskChanged(id: string): void
```

Tells watchers of `tasksDir()` to read the task again; call it once the news can be read in the task's log.
Never throws: the entry is recorded, a failed signal is only logged.

**`stopAllRunners`** · `packages/agent-factory/src/task/core-test-kit.ts:59-63` · function · ×2 files · ×2 uses

```ts
export async function stopAllRunners(): Promise<void>
```

Stops the runners of every wave and task of the factory home, as a case's cleanup does.

**`stopRunners`** · `packages/agent-factory/src/task/launch.ts:442-444` · function · ×2 files · ×2 uses

```ts
export function stopRunners(record: Pick<TaskRecord, "id" | "sessionId">): Promise<void>
```

Ends the task's runners (SIGTERM: the runner aborts its run and frees its pi-slot).

**`stopToolServer`** · `packages/agent-factory/src/task/core-test-kit.ts:98-105` · function · ×2 files · ×2 uses

```ts
export async function stopToolServer(): Promise<void>
```

Stops the tool server of the test's home, which outlives the runners that started it. The lock's holder is read at
each look: a starter hands the lock to its server, and a runner still at work starts the next one. While this process
holds it, the look waits: it must not signal itself. A server killed, or ended while it still starts, leaves its lock
behind: a holder that no longer runs counts as stopped.

**`summarize`** · `packages/agent-factory/src/task/task-views.ts:91-145` · function · ×2 files · ×2 uses

```ts
export function summarize(entries: Record<string, unknown>[]): SessionSummary
```

The plugin's reducer (`rebuild`), and what it leaves out: usage, the coder's last message (its answer to the commit
message ask does not count) and its hand-overs. Prose is never searched for a hand-over.

**`taskLastFacts`** · `packages/agent-factory/src/task/task-views.ts:292-295` · function · ×2 files · ×2 uses

```ts
export function taskLastFacts({ view, scouts }: TaskLook): Map<string, string>
```

The last fact its records hold of each run of the task, by agent handle: its coder's last state entry, its scouts' ends.

**`taskTimeline`** · `packages/agent-factory/src/task/task-views.ts:531-538` · function · ×2 files · ×3 uses

```ts
export async function taskTimeline(record: TaskRecord, since: number): Promise<{ entries: TimelineEntry[]; next: number }>
```

The task's entries after the cursor `since` (0: from the start), oldest first; `next` is the cursor behind them.

**`tasksIn`** · `packages/agent-factory/src/task/task-views.ts:561-566` · function · ×2 files · ×2 uses

```ts
export async function tasksIn(repo: string | undefined, tag: string | undefined): Promise<TaskRecord[]>
```

The tasks of `repo` (every repository's without), only those in the tag group `tag` when given.

**`testFiles`** · `packages/agent-factory/src/task/task-shape.ts:35-40` · function · ×2 files · ×2 uses

```ts
export function testFiles(task: TaskBody, kinds: readonly TestKind[] = FILE_TEST_KINDS): string[]
```

The repository paths of the test files `task` names under `kinds`, each once; none for a text task or a `ui` test.

**`trackGates`** · `packages/agent-factory/src/task/gate-progress.ts:125-154` · function · ×2 files · ×2 uses

```ts
export async function trackGates(id: string, gates: readonly string[][]): Promise<GateTracker>
```

Publishes the progress of `gates`, all the gates the landing or proof `id` runs.

**`trackSummaryReads`** · `packages/agent-factory/src/task/task-views.ts:185-189` · function · ×2 files · ×2 uses

```ts
export async function trackSummaryReads<T>(read: () => Promise<T>): Promise<{ value: T; isComplete: boolean }>
```

What `read` answers. `isComplete`: false when a session it summarized lacks its threads' messages, the engine being
unreachable and no summary of it stored.

**`workspaceLandingGates`** · `packages/agent-factory/src/task/gates.ts:210-213` · function · ×2 files · ×2 uses

```ts
export function workspaceLandingGates(config: FactoryConfig): string[][]
```

The gates of a workspace's landing: `task_gates` alone with `gates_at_task_merge: false` where the repository has any, else `gates` too.

**`worktreeOfBranch`** · `packages/agent-factory/src/task/launch.ts:77-83` · function · ×2 files · ×4 uses

```ts
export async function worktreeOfBranch(repo: string, branch: string): Promise<string | undefined>
```

The path of the worktree that has `branch` checked out, if any.

**`writeSession`** · `packages/agent-factory/src/task/core-test-kit.ts:248-253` · function · ×2 files · ×2 uses

```ts
export function writeSession(record: TaskRecord, entries: object[]): string
```

**`ANSWER_FINDINGS_ORDER`** · `packages/agent-factory/src/task/state.ts:457` · constant · ×1 files · ×1 uses

```ts
export const ANSWER_FINDINGS_ORDER
```

What a coder is to do with the review findings it is given.

**`ANSWER_MAX_BYTES`** · `packages/agent-factory/src/task/diff-pages.ts:13` · constant · ×1 files · ×1 uses

```ts
export const ANSWER_MAX_BYTES
```

What one tool answer may hold, with room for the lines around it.

**`AnswerBlock`** · `packages/agent-factory/src/task/diff-pages.ts:178` · type · ×1 files · ×2 uses

```ts
export type AnswerBlock
```

One of the texts an answer is made of, with the name its reader knows it by.

**`BROWSER_COMMANDS`** · `packages/agent-factory/src/task/review-browser.ts:78` · constant · ×1 files · ×2 uses

```ts
export const BROWSER_COMMANDS
```

**`COMMIT_BODY_MAX_CHARS`** · `packages/agent-factory/src/task/commitmsg.ts:19` · unknown · ×1 files · ×1 uses

**`COMMIT_BODY_MAX_LINES`** · `packages/agent-factory/src/task/commitmsg.ts:19` · unknown · ×1 files · ×1 uses

**`COMMIT_TITLE_MAX_CHARS`** · `packages/agent-factory/src/task/commitmsg.ts:19` · unknown · ×1 files · ×1 uses

**`ChangelogEntry`** · `packages/agent-factory/src/task/landing-commit.ts:25` · type · ×1 files · ×1 uses

```ts
export type ChangelogEntry
```

A changelog entry of a landing; `goal`: the index of the `CleanLanding` goal whose commit it names, absent: the landing commit.

**`CoderHandOver`** · `packages/agent-factory/src/task/coder-hand-over.ts:86-105` · interface · ×1 files · ×2 uses

```ts
export interface CoderHandOver
```

**`CoderHost`** · `packages/agent-factory/src/task/coder-inbox.ts:49-63` · interface · ×1 files · ×1 uses

```ts
export interface CoderHost
```

What the inbox needs of the process that runs the coder.

**`CoderInbox`** · `packages/agent-factory/src/task/coder-inbox.ts:65-73` · interface · ×1 files · ×1 uses

```ts
export interface CoderInbox
```

**`ContractRef`** · `packages/agent-factory/src/task/task-shape.ts:20` · type · ×1 files · ×2 uses

```ts
export type ContractRef
```

What the task builds against: a contract of the plan, or one fact of it.

**`ContractStamp`** · `packages/agent-factory/src/task/tasks.ts:62` · type · ×1 files · ×4 uses

```ts
export type ContractStamp
```

A contract as a task saw it: the hash of the whole and of each fact (by its path in the store).

**`DIFF_STARTS`** · `packages/agent-factory/src/task/task-steps.ts:17` · constant · ×1 files · ×1 uses

```ts
export const DIFF_STARTS
```

Where a task's diff starts: its target branch, or the commit the task started on.

**`DONE_REFUSAL`** · `packages/agent-factory/src/task/launch.ts:351` · constant · ×1 files · ×1 uses

```ts
export const DONE_REFUSAL
```

A done task of a wave takes no message: more work for the wave is `waves.add`; a cancelled one keeps what it did.

**`ENGINE_REASON_PREFIX`** · `packages/agent-factory/src/task/state.ts:36` · constant · ×1 files · ×1 uses

```ts
export const ENGINE_REASON_PREFIX
```

Starts the reason of a task blocked because it lost the engine.

**`EntryData`** · `packages/agent-factory/src/task/state.ts:192-211` · interface · ×1 files · ×1 uses

```ts
export interface EntryData
```

The data of each `custom` entry the extension writes, by its `customType`.

**`EntryDraft`** · `packages/agent-factory/src/task/state.ts:221` · type · ×1 files · ×1 uses

```ts
export type EntryDraft
```

**`EntryType`** · `packages/agent-factory/src/task/state.ts:213` · type · ×1 files · ×1 uses

```ts
export type EntryType
```

**`FETCH_INTERVAL_MS`** · `packages/agent-factory/src/task/thread-task.ts:140` · constant · ×1 files · ×2 uses

```ts
export const FETCH_INTERVAL_MS
```

How often a runner fetches the coder's messages without any news: the safety net for a missed signal, and the retry of a failed fetch.

**`GateRecord`** · `packages/agent-factory/src/task/gates.ts:74` · type · ×1 files · ×1 uses

```ts
export type GateRecord
```

Whose gate run it is, as its gate fact names it (contract run-facts). With `merges` (a batch) `kind` stays that of
the merge running it, which decides the cores it books; the fact says `merge_batch`.

**`GateRequirement`** · `packages/agent-factory/src/task/merge.ts:57-66` · type · ×1 files · ×2 uses

```ts
export type GateRequirement
```

The gates a merge passes in the queue.

**`HAND_OVER_ASK_TYPE`** · `packages/agent-factory/src/task/coder-hand-over.ts:18` · constant · ×1 files · ×1 uses

```ts
export const HAND_OVER_ASK_TYPE
```

The type of the message that asks a coder for the hand-over its round ended without.

**`IndexedTask`** · `packages/agent-factory/src/task/tasks.ts:65` · type · ×1 files · ×7 uses

```ts
export type IndexedTask
```

A line of the task index: the fields of a record that never change after its first write.

**`KEPT_SEVERITY`** · `packages/agent-factory/src/task/findings.ts:15` · constant · ×1 files · ×2 uses

```ts
export const KEPT_SEVERITY: Severity
```

The severity of what the factory itself keeps or downgrades: it never rejects.

**`KILLED_EXIT`** · `packages/agent-factory/src/task/state.ts:399` · constant · ×1 files · ×1 uses

```ts
export const KILLED_EXIT
```

The exit a gate fact holds for a step a signal ended.

**`LandHookEnd`** · `packages/agent-factory/src/task/land-hook.ts:63-70` · interface · ×1 files · ×2 uses

```ts
export interface LandHookEnd extends LandHook
```

**`LandingCommit`** · `packages/agent-factory/src/task/commitmsg.ts:19` · unknown · ×1 files · ×1 uses

**`LandingGoal`** · `packages/agent-factory/src/task/landing-commit.ts:35-39` · interface · ×1 files · ×1 uses

```ts
export interface LandingGoal
```

**`MergeOutcome`** · `packages/agent-factory/src/task/merge.ts:135-138` · interface · ×1 files · ×1 uses

```ts
export interface MergeOutcome
```

**`MergedTask`** · `packages/agent-factory/src/task/prepare-branch.ts:43` · type · ×1 files · ×1 uses

```ts
export type MergedTask
```

A task as a merge takes it, also a wave or a plan landing: its agents play no part in a merge.

**`MessageRoute`** · `packages/agent-factory/src/task/ops.ts:233-239` · type · ×1 files · ×2 uses

```ts
export type MessageRoute
```

What a message to the task does, by its state; the host applies it in its own way:
- `merging`, `done`: refused (a done task of a wave, `refusesDone`)
- `answer`: the answer to the open question, `resumeAnswered` continues its round
- `into_round`: the task is not resting, the message goes into its running round
- `opens`: a resting task, `startRun` opens a run with `opening`
- `blocked`: the opening failed, the task already ended `blocked` with `reason`

**`NEWS_POLL_MS`** · `packages/agent-factory/src/task/thread-task.ts:136` · constant · ×1 files · ×1 uses

```ts
export const NEWS_POLL_MS
```

How often a runner looks for the task's signal and new inbox lines, which costs no read of the session log.

**`ORCHESTRATOR_NOTICE_TYPE`** · `packages/agent-factory/src/task/output-limits.ts:32` · constant · ×1 files · ×1 uses

```ts
export const ORCHESTRATOR_NOTICE_TYPE
```

**`OUTPUT_STOP_TYPE`** · `packages/agent-factory/src/task/output-limits.ts:29` · constant · ×1 files · ×1 uses

```ts
export const OUTPUT_STOP_TYPE
```

**`OpResult`** · `packages/agent-factory/src/task/ops.ts:72` · type · ×1 files · ×2 uses

```ts
export type OpResult
```

**`OpsDeps`** · `packages/agent-factory/src/task/ops.ts:95-123` · interface · ×1 files · ×1 uses

```ts
export interface OpsDeps
```

The session state and the Pi capabilities the operations use.

**`PushOutcome`** · `packages/agent-factory/src/task/land-hook.ts:56-61` · interface · ×1 files · ×2 uses

```ts
export interface PushOutcome
```

What a push of a landing or of a plan's central branch did.

**`RecordedFinding`** · `packages/agent-factory/src/task/findings.ts:12` · type · ×1 files · ×1 uses

```ts
export type RecordedFinding
```

**`RecordedReview`** · `packages/agent-factory/src/task/state.ts:93` · type · ×1 files · ×1 uses

```ts
export type RecordedReview
```

A review as a task's session holds it: its findings in the form of the release that wrote it.

**`SNAPSHOT_VERSION`** · `packages/agent-factory/src/task/state.ts:123` · constant · ×1 files · ×1 uses

```ts
export const SNAPSHOT_VERSION
```

The shape of `Snapshot` in a cached session summary (`cache/sessions`): a cache of another version is read again. Raise it with every change of Snapshot or of the summary.

**`STATUS_KEY`** · `packages/agent-factory/src/task/ops.ts:68` · constant · ×1 files · ×1 uses

```ts
export const STATUS_KEY
```

Shows what the pipeline does: set while a round, a review or a merge runs.

**`ScoutRead`** · `packages/agent-factory/src/task/task-views.ts:267` · type · ×1 files · ×5 uses

```ts
export type ScoutRead
```

A scout's view, its own usage (contract runs: null once it began running without a session file), the tokens its session holds now and its first turn's usage.

**`SessionEntry`** · `packages/agent-factory/src/task/output-limits.ts:36` · type · ×1 files · ×1 uses

```ts
export type SessionEntry
```

**`TAG`** · `packages/agent-factory/src/task/core-test-kit.ts:263` · constant · ×1 files · ×1 uses

```ts
export const TAG
```

**`TaskBody`** · `packages/agent-factory/src/task/task-shape.ts:29` · type · ×1 files · ×2 uses

```ts
export type TaskBody
```

**`TextBody`** · `packages/agent-factory/src/task/task-shape.ts:22` · type · ×1 files · ×1 uses

```ts
export type TextBody
```

A task as one text: the supervisor's, the reviewer's fix, the factory's own (conflict, minors).

**`WhatLands`** · `packages/agent-factory/src/task/merge.ts:46-54` · type · ×1 files · ×1 uses

```ts
export type WhatLands
```

What a merge puts on the target, as `CentralRules.landsAs` names it. `committed-worktree` commits the worktree as one
commit (a task, a workspace); the others take the branch's commits as they are, from a clean worktree.

**`answeredReview`** · `packages/agent-factory/src/task/findings.ts:151-153` · function · ×1 files · ×1 uses

```ts
export function answeredReview<Review extends { findings: readonly Finding[] }>(review: Review): Omit<Review, "findings"> & { findings: AnsweredFinding[] }
```

A review of a task or wave as published.

**`applyEntry`** · `packages/agent-factory/src/task/state.ts:318-321` · function · ×1 files · ×4 uses

```ts
export function applyEntry<K extends EntryType>(snapshot: Snapshot | undefined, customType: K, data: EntryData[K], at = new Date().toISOString()): Snapshot | undefined
```

**`approvedFrom`** · `packages/agent-factory/src/task/state.ts:406-408` · function · ×1 files · ×1 uses

```ts
export function approvedFrom(status: ReviewStatus, findings: readonly Finding[]): boolean
```

`approved` is never the reviewer's own claim: it follows from the severities.

**`askSupervisor`** · `packages/agent-factory/src/task/ops.ts:172-175` · function · ×1 files · ×1 uses

```ts
export function askSupervisor(deps: OpsDeps, current: Snapshot, text: string, ask?: DecisionAsk, message?: string): void
```

The coder's question to its partner: the task rests in `waiting_answer` until it is answered. `message`: its id in the
coder's pool, absent for a task the factory has no record of, whose coder has no pool.

**`blockCause`** · `packages/agent-factory/src/task/state.ts:61-63` · function · ×1 files · ×1 uses

```ts
export function blockCause(reason: string | null): WorkCause
```

The cause of a blocked task's stored `reason`; `other` for one no release here writes, or none.

**`blocksPage`** · `packages/agent-factory/src/task/diff-pages.ts:191-197` · function · ×1 files · ×1 uses

```ts
export function blocksPage(blocks: readonly AnswerBlock[], part = 1): string
```

`textPage` of `blocks` one after the other; the first part of a long answer starts with its size and its largest blocks.

**`boundaryDrafts`** · `packages/agent-factory/src/task/output-limits.ts:127-134` · function · ×1 files · ×1 uses

```ts
export async function boundaryDrafts<SyncDraft>(entries: readonly SessionEntry[], settings: Settings, { goesOn, hasHandOverTool }: { goesOn: boolean; hasHandOverTool: boolean }, sync: () => Promise<SyncDraft | undefined>)
```

The messages due at a step boundary of a running agent. `goesOn`: another model request follows anyway. A report is
asked only of an agent that goes on; the stop always gets its one turn to hand over.

**`boundarySync`** · `packages/agent-factory/src/task/worktree-sync.ts:39-46` · function · ×1 files · ×1 uses

```ts
export async function boundarySync(exec: Exec, cwd: string, task: SyncedTask, record: SyncedRecord | undefined, syncRecords: SyncRecords, isMergeConflictRound = false): Promise<string | null>
```

Merges the mainBranch's tip into the worktree `cwd` of a running coder's `task`; the text the coder must read of it,
null when none. A failure is logged and leaves the coder's turn as it is.
`isMergeConflictRound`: the task's merge already told the coder of its conflict.

**`bulletList`** · `packages/agent-factory/src/task/state.ts:419` · constant · ×1 files · ×4 uses

```ts
export const bulletList
```

**`cachedSummary`** · `packages/agent-factory/src/task/task-views.ts:231-264` · function · ×1 files · ×1 uses

```ts
export async function cachedSummary<Summary extends SessionSummary>(session: AgentSession, cacheSuffix: string, summarizeEntries: (entries: Record<string, unknown>[]) => Summary): Promise<Summary>
```

What `summarizeEntries` makes of the session's entries (none: of an empty list), run again only when the session
changed: its file, its threads or its activity marker; a thread session's also after a while (`isReusable`).
- On disk too, so that a new process does not read every session ever run: that of a finished task (`done`,
  `cancelled`), of a file at rest and of a thread session with a marker, in
  `cache/sessions/<file name, without one the session id><cacheSuffix>`, one suffix per `summarizeEntries`
- Never kept when the engine was unreachable: the threads' messages are missing in it
- `summarizeEntries`' result must survive JSON; a changed shape raises `SNAPSHOT_VERSION`

**`caseDir`** · `packages/agent-factory/src/task/core-test-kit.ts:46` · constant · ×1 files · ×2 uses

```ts
export let caseDir: string
```

**`changelogText`** · `packages/agent-factory/src/task/commitmsg.ts:89-91` · function · ×1 files · ×1 uses

```ts
export function changelogText(message: CommitMessage): string
```

The changelog entry of a change committed with `message`: the one written for it, else its body.

**`checkCoderDone`** · `packages/agent-factory/src/task/coder-hand-over.ts:56-70` · constant · ×1 files · ×1 uses

```ts
export const checkCoderDone
```

Each answered finding is one the task was given or its request names, answered once; a round that ends the work gives its commit's message, a stopped one says what is unfinished.

**`checkSubmitVerdict`** · `packages/agent-factory/src/task/reviewer.ts:50-67` · constant · ×1 files · ×1 uses

```ts
export const checkSubmitVerdict
```

Each finding names its fix, a rejecting one also its failing scenario, each failed UI check its screenshot, and each
given earlier finding is named once.

**`closeSpan`** · `packages/agent-factory/src/task/state.ts:113-115` · function · ×1 files · ×4 uses

```ts
export function closeSpan<K extends string>(spent: Spent<K>, key: K, at: string): Spent<K>
```

Closes the open span at `at` and counts it for `key`.

**`conflictMessage`** · `packages/agent-factory/src/task/ops.ts:142-144` · function · ×1 files · ×2 uses

```ts
export function conflictMessage(round: number, content: string): CoderMessage
```

The feedback message of a `conflict` round that opens a run.

**`createCoderHandOver`** · `packages/agent-factory/src/task/coder-hand-over.ts:119-208` · function · ×1 files · ×1 uses

```ts
export function createCoderHandOver(host: CoderHandOverHost): CoderHandOver
```

The hand-overs of the task in `host`.

**`createWorktree`** · `packages/agent-factory/src/task/launch.ts:97-115` · function · ×1 files · ×1 uses

```ts
export async function createWorktree(exec: Exec, repo: string, name: string, base: string): Promise<string>
```

The new worktree's path. A failure removes what the attempt left (a worktree on `name`, the branch `name`) and names what stays.

**`currentTasks`** · `packages/agent-factory/src/task/task-views.ts:544-548` · function · ×1 files · ×1 uses

```ts
export async function currentTasks(records: readonly TaskRecord[], listedWaveIds: ReadonlySet<string>): Promise<TaskRecord[]>
```

Those of `records` in the default listing: unfinished, of a wave in `listedWaveIds`, or outside waves and ended within `RECENT_TASKS_MS`.

**`diffPage`** · `packages/agent-factory/src/task/diff-pages.ts:142-158` · function · ×1 files · ×1 uses

```ts
export function diffPage(diff: { paths: readonly string[]; patch: string }, { paths, part = 1 }: { paths?: readonly string[]; part?: number }): string
```

Part `part` (default 1) of the diff, or of its `paths`. Part 1 starts with the changed files; every part but the last
ends with the call for the next. `invalid` for a part the diff does not have.

**`disputedText`** · `packages/agent-factory/src/task/findings.ts:136-139` · function · ×1 files · ×1 uses

```ts
export function disputedText(disputed: readonly Finding[], { answers = [], earlier = [] }: { answers?: readonly FindingAnswer[]; earlier?: readonly EarlierFinding[] }): string
```

The disputed findings whole, each with both sides' reasons, for who rules on them.

**`dueOrchestratorNotice`** · `packages/agent-factory/src/task/output-limits.ts:85-89` · function · ×1 files · ×1 uses

```ts
export function dueOrchestratorNotice(entries: Iterable<SessionEntry>): string | null
```

The notice an orchestrator is told before its next model request, null when none is due.

**`endCancelRequest`** · `packages/agent-factory/src/task/tasks.ts:155-157` · function · ×1 files · ×2 uses

```ts
export async function endCancelRequest(id: string): Promise<void>
```

**`endRound`** · `packages/agent-factory/src/task/ops.ts:371-386` · function · ×1 files · ×1 uses

```ts
export async function endRound(deps: OpsDeps, current: Snapshot, stopReason: string | null): Promise<RoundResult>
```

The steps of the round a coder run ended, not aborted, its hand-over recorded in `current`: `stopReason` blocks it as it
is (an agent error, the output limit), else the round's pipeline runs.

**`engineReason`** · `packages/agent-factory/src/task/thread-task.ts:152` · constant · ×1 files · ×1 uses

```ts
export const engineReason
```

The reason of a task blocked because it lost the engine, or the message pools without which its coder cannot ask.

**`fakeRecord`** · `packages/agent-factory/src/task/core-test-kit.ts:226-240` · function · ×1 files · ×1 uses

```ts
export function fakeRecord(id: string, repo: string): TaskRecord
```

**`finishMerge`** · `packages/agent-factory/src/task/ops.ts:426-446` · function · ×1 files · ×1 uses

```ts
export async function finishMerge(deps: OpsDeps, current: Snapshot): Promise<void>
```

The merge of a task in `merging`, with the entries it ends in. Started without being awaited, from `agent_settled`
after a passed `auto` round and from `applyReviewed`. A rebase that conflicts, or a merge gate that fails on the
rebased branch, sends its feedback, which starts the coder's round unless the run's rounds are used up.

**`followUpMessages`** · `packages/agent-factory/src/task/state.ts:355-375` · function · ×1 files · ×1 uses

```ts
export function followUpMessages(entries: Iterable<{ type: string }>): string[]
```

The user's messages to the task of a session branch after its request, in order: the user `message` entries after
the `factory-task` entry but the first (the request `/factory start` sends), `/factory` commands and the prompts of
`/factory retry`. Feedback is a `custom_message` entry and never one of them. A thread task's log holds no user
`message` entries: its messages are the `factory-message` entries.

**`gatesSection`** · `packages/agent-factory/src/task/reviewer.ts:201-206` · function · ×1 files · ×1 uses

```ts
export function gatesSection(gates: GateData[]): string[]
```

The prompt lines on the gates the reviewed state passed (each step's command, time and output tail, which names a
test step's files): the reviewer reads them instead of running them again.

**`handedOverMessage`** · `packages/agent-factory/src/task/commitmsg.ts:83-86` · function · ×1 files · ×1 uses

```ts
export function handedOverMessage({ changelog, ...message }: CommitMessage): CommitMessage
```

A handed-over message as it is passed on: its changelog entry normalised like every entry, an empty one dropped.

**`indentedInItem`** · `packages/agent-factory/src/task/findings.ts:58-60` · function · ×1 files · ×1 uses

```ts
export function indentedInItem(text: string): string
```

Indents the further lines of `text`, so they stay within the Markdown list item it is written into.

**`innerReruns`** · `packages/agent-factory/src/task/gates.ts:103-117` · function · ×1 files · ×1 uses

```ts
export function innerReruns(output: string): { flaky: string[]; failing: string[]; reran: boolean }
```

What the output's last line, its `gate-reruns:` trailer, says the step reran: `flaky` (passed then), `failing`
(failed again), `reran` whether it reran anything.

**`integrateTarget`** · `packages/agent-factory/src/task/prepare-branch.ts:166-185` · function · ×1 files · ×1 uses

```ts
export async function integrateTarget(exec: Exec, cleanup: Exec, root: string, task: MergedTask, keepCommits = false): Promise<string[] | null>
```

Brings the target into the branch of `root`; the conflicting files, else null.
- A branch holding the target stays as it is
- One whose commits others hold (`keepCommits`: a wave, a plan) or with merge commits of its own gets the target merged in
- Any other is rebased; from a stack commit only its own commits replay
- A stacked branch with merge commits holds the predecessors' changes as they were when it started, not as they
  landed: its merge takes out what the target does not hold of them, also when the branch holds the target already
  (`withoutStackLeftovers`)

**`isConventionalTitle`** · `packages/agent-factory/src/task/commitmsg.ts:24-26` · function · ×1 files · ×1 uses

```ts
export function isConventionalTitle(title: string): boolean
```

**`isOutputStopped`** · `packages/agent-factory/src/task/output-limits.ts:96-98` · function · ×1 files · ×6 uses

```ts
export function isOutputStopped(entries: Iterable<SessionEntry>): boolean
```

Whether the stop was told in the current round: the agent's tool calls are refused and its round ends blocked.

**`isResting`** · `packages/agent-factory/src/task/state.ts:30` · constant · ×1 files · ×3 uses

```ts
export const isResting
```

**`isTaskTag`** · `packages/agent-factory/src/task/tasks.ts:71-73` · function · ×1 files · ×1 uses

```ts
export function isTaskTag(tag: string): boolean
```

**`keepsChangelog`** · `packages/agent-factory/src/task/ops.ts:194-196` · function · ×1 files · ×1 uses

```ts
export async function keepsChangelog(deps: RecordingDeps): Promise<boolean>
```

Whether the repository of the session's task keeps a changelog.

**`landHooksDir`** · `packages/agent-factory/src/task/land-hook.ts:92` · constant · ×1 files · ×1 uses

```ts
export const landHooksDir
```

**`landHooksOf`** · `packages/agent-factory/src/task/land-hook.ts:325-336` · function · ×1 files · ×1 uses

```ts
export async function landHooksOf(origin: string): Promise<{ ended: LandHookEnd[]; isRunning: boolean }>
```

The hooks `origin` declared, read once: a hook that ends meanwhile cannot be missed by both answers.

**`lastActivity`** · `packages/agent-factory/src/task/task-views.ts:381-387` · function · ×1 files · ×1 uses

```ts
export async function lastActivity(session: AgentSession, threadActivityAt: string | null): Promise<number | null>
```

When the session's agent last did something (epoch ms), null before anything: the last write of a Pi session's file; of
a session with engine threads, whose work is in their transcripts, `threadActivityAt` (its summary's).

**`lockTaskInPi`** · `packages/agent-factory/src/task/tasks.ts:279-283` · function · ×1 files · ×1 uses

```ts
export async function lockTaskInPi(id: string): Promise<void>
```

`lockTask` for a user's Pi session that works the task itself. Its process may name the session in its arguments, as
a runner does, so it says who it is before it holds the lock.

**`makeRepo`** · `packages/agent-factory/src/task/core-test-kit.ts:130-139` · function · ×1 files · ×1 uses

```ts
export function makeRepo(withConfig = true, name = "repo"): string
```

A repo on `main` with one commit, `factory.yaml` in it unless `withConfig` is false.

**`mergeTask`** · `packages/agent-factory/src/task/merge.ts:384-391` · function · ×1 files · ×1 uses

```ts
export async function mergeTask(input: MergeInput): Promise<MergeOutcome>
```

**`messageRoundDrafts`** · `packages/agent-factory/src/task/pipeline.ts:70-72` · function · ×1 files · ×1 uses

```ts
export function messageRoundDrafts(round: number): Draft[]
```

The round a queued message gets after round `round` ended. That message starts a coder turn right after the
boundary, with no `before_agent_start`.

**`newTaskSession`** · `packages/agent-factory/src/task/ops.ts:137-139` · function · ×1 files · ×1 uses

```ts
export function newTaskSession(): TaskSession
```

**`openCoderInbox`** · `packages/agent-factory/src/task/coder-inbox.ts:76-142` · function · ×1 files · ×1 uses

```ts
export function openCoderInbox(host: CoderHost, unsent: readonly string[] = []): CoderInbox
```

`unsent`: texts of earlier messages the host has taken back from its engine and sends again itself.

**`outputStopRefusal`** · `packages/agent-factory/src/task/output-limits.ts:26-27` · constant · ×1 files · ×1 uses

```ts
export const outputStopRefusal
```

Why a tool call after the stop is refused.

**`overviewsUpFrom`** · `packages/agent-factory/src/task/map-gaps.ts:111-116` · function · ×1 files · ×1 uses

```ts
export async function overviewsUpFrom(repositoryDir: string, directories: string[], options: StoreOptions & { commit: string }): Promise<DirectoryPath[]>
```

`directories` and those above them that have an overview: what rewriting the overviews of `directories` can make stale.

**`ownSubjects`** · `packages/agent-factory/src/task/landing-commit.ts:42-45` · function · ×1 files · ×1 uses

```ts
export async function ownSubjects(exec: Exec, root: string, onto: string, head: string): Promise<string[]>
```

The subjects of a branch's own commits: `onto..head` oldest first, without merges.

**`pagesWrittenForOtherCode`** · `packages/agent-factory/src/task/map-gaps.ts:87-108` · function · ×1 files · ×1 uses

```ts
export async function pagesWrittenForOtherCode(repositoryDir: string, stale: StaleMapPages, options: StoreOptions & { base: string; commit: string }): Promise<StalePaths>
```

The pages of `stale` whose text shown at `commit` did not fit the code at `base`: it is not the version shown there, or
was stale there. A diff from `base` does not settle whether such a text holds.

**`pushLanded`** · `packages/agent-factory/src/task/land-hook.ts:254-309` · function · ×1 files · ×1 uses

```ts
export async function pushLanded(repo: string, branch: string, commit: string, config: FactoryConfig, gates: GateRequirement): Promise<LandedPush | null>
```

Pushes `commit`, landed on `branch`, to the branch's upstream; null with `push: false`. When other hosts landed
meanwhile, their commits come in and the merge of both is pushed once `gates`, those of the landing itself, passed on it.
Whatever is pushed also passes the gates of each earlier landing in it whose push was refused by its checks.

**`pushPlanCentral`** · `packages/agent-factory/src/task/land-hook.ts:315-322` · function · ×1 files · ×1 uses

```ts
export async function pushPlanCentral(repo: string, branch: string, target: string, commit: string, config: FactoryConfig): Promise<PushOutcome>
```

Pushes `commit` as `refs/heads/<branch>` to the remote of `target`'s upstream; its line is the pushed ref
(`<remote>/<branch> at <commit>`) or why it was not pushed.

**`readDiffText`** · `packages/agent-factory/src/task/reviewer.ts:29-33` · function · ×1 files · ×1 uses

```ts
export function readDiffText(json: string, paths?: readonly string[], part?: number): string
```

`read_diff`'s text of the diff file `json` (`{paths, patch}`): one part of it (`diffPage`), of only `paths` when given.

**`readFindings`** · `packages/agent-factory/src/task/findings.ts:29-42` · function · ×1 files · ×2 uses

```ts
export function readFindings(round: number, recorded: readonly RecordedFinding[]): Finding[]
```

Reads the findings recorded for a review's `round`. An older one gets the same id from every log that holds it.

**`readSeverityCounts`** · `packages/agent-factory/src/task/findings.ts:45-48` · function · ×1 files · ×1 uses

```ts
export function readSeverityCounts(recorded: Readonly<Record<string, number>>): Record<Severity, number>
```

Counts by severity as an ended wave's figures recorded them, under today's names.

**`record`** · `packages/agent-factory/src/task/ops.ts:147-150` · function · ×1 files · ×1 uses

```ts
export function record<K extends EntryType>(deps: RecordingDeps, customType: K, data: EntryData[K]): void
```

Appends an entry and keeps the snapshot in step with it.

**`recordAnswerWait`** · `packages/agent-factory/src/task/coder-inbox.ts:153-156` · function · ×1 files · ×1 uses

```ts
export async function recordAnswerWait(task: Pick<TaskRecord, "id" | "wave" | "role">, askedAt: string): Promise<void>
```

Records how long a wave's task waited for the answer that ends its pause now; spans are a wave's figures, a lone task has none.

**`recordOf`** · `packages/agent-factory/src/task/core-test-kit.ts:176-180` · function · ×1 files · ×1 uses

```ts
export async function recordOf(view: TaskView): Promise<TaskRecord>
```

The record of a started task.

**`refreshTarget`** · `packages/agent-factory/src/task/upstream.ts:138-143` · function · ×1 files · ×1 uses

```ts
export function refreshTarget(repo: string, branch: string, config: FactoryConfig, log: (text: string) => void = console.error): () => Promise<void>
```

`MergeInput.refreshTarget` for a landing on `branch`: only fast-forwards it. A problem is logged only, the landing goes on
with the local branch.

**`rejectingText`** · `packages/agent-factory/src/task/findings.ts:126-133` · function · ×1 files · ×1 uses

```ts
export function rejectingText(findings: readonly Finding[], earlier: readonly EarlierFinding[] = [], rulings: readonly FindingRuling[] = []): string
```

The findings that reject, each whole; one the reviewer kept open (`earlier`) or a ruling upheld says why.

**`requestCancel`** · `packages/agent-factory/src/task/tasks.ts:147-149` · function · ×1 files · ×1 uses

```ts
export async function requestCancel(id: string): Promise<void>
```

Records that the task is to be cancelled, until `endCancelRequest`.

**`requireConventionalTitle`** · `packages/agent-factory/src/task/commitmsg.ts:29-31` · function · ×1 files · ×1 uses

```ts
export function requireConventionalTitle(what: string, title: string): void
```

Refuses a wave or task title that is no conventional commit subject; `what` names it in the refusal.

**`requireRunnerStarted`** · `packages/agent-factory/src/task/launch.ts:305-317` · function · ×1 files · ×1 uses

```ts
export async function requireRunnerStarted(record: TaskRecord, statesBefore: number, signal?: AbortSignal): Promise<void>
```

After a command that starts the task's runner: waits until the session has more than `statesBefore` `factory-state`
entries (the runner runs) or the runner ended without one (`failed`, `runnerStartFailure`). A runner still
alive after `RUNNER_START_WAIT_MS` or waiting for a pi-slot counts as started; `signal` ends the wait.

**`rests`** · `packages/agent-factory/src/task/task-views.ts:432-434` · function · ×1 files · ×1 uses

```ts
export function rests(view: TaskView): boolean
```

No runner lives and nothing moves the task on by itself: its state is a resting one, or it is interrupted. A task
waiting for the factory (`isFactoryTurn`: its wave's reviewer) does not rest.

**`resumeAnswered`** · `packages/agent-factory/src/task/ops.ts:181-184` · function · ×1 files · ×1 uses

```ts
export function resumeAnswered(deps: OpsDeps, current: Snapshot): void
```

The message that answers the open question: the coder continues the same round. Unlike `startRun` it opens no round
(the run's budget stays spent) and `openRun` does not come first, so the worktree is neither squashed nor rebased.

**`resumeTask`** · `packages/agent-factory/src/task/ops.ts:537-553` · function · ×1 files · ×1 uses

```ts
export async function resumeTask(deps: OpsDeps, current: Snapshot): Promise<void>
```

A task the session went down under: a merge that landed is recorded, anything else ends `blocked`/`interrupted`. A
rebase a dead merge leaves in progress is aborted; one that cannot be is named in the reason. When whether the merge landed cannot be told (git or factory.yaml
fails), the task ends `blocked` with an `infra:` reason instead: reading it as not landed would retry a landed merge.

**`routeMessage`** · `packages/agent-factory/src/task/ops.ts:245-256` · function · ×1 files · ×2 uses

```ts
export async function routeMessage(deps: OpsDeps, current: Snapshot, waveId: () => Promise<string | null>): Promise<MessageRoute>
```

Routes a message to the task `current`; the one place that decides it for both coder hosts. `waveId` is asked only
for a resting task. A resting task's run is checked (`openRun`) here, which throws what `openRun` throws.

**`runReviewBrowser`** · `packages/agent-factory/src/task/review-browser.ts:231-267` · function · ×1 files · ×1 uses

```ts
export async function runReviewBrowser(input: BrowserInput, value: ReviewValue, exec: Exec, cwd: string, signal?: AbortSignal): Promise<BrowserResult>
```

Runs a reviewer's browser call on the preview; refused before agent-browser runs when it would leave it.

**`runTaskVerb`** · `packages/agent-factory/src/task/ops.ts:407-419` · function · ×1 files · ×1 uses

```ts
export async function runTaskVerb(deps: OpsDeps, args: string): Promise<OpResult>
```

A `/factory` task verb (`args` without `/factory`): start, init, retry, cancel, reviewed.

**`runnerHolding`** · `packages/agent-factory/src/task/core-test-kit.ts:160-165` · function · ×1 files · ×2 uses

```ts
export async function runnerHolding(lock: string, id: string, env: Record<string, string | undefined>, script = RUNNER_STAND_IN): Promise<Bun.Subprocess>
```

Starts a runner stand-in with `id` among its arguments and hands it the `lock`, as a poke or `sendCommand` does:
`liveWaveRunners` or `liveRunners` finds it. It ends once `$FACTORY_FAKE_RUNNER_END` exists, sending nothing but giving the lock
up (a killed one leaves it behind), or runs the given `script` (`bun -e`) instead.

**`runnerStartFailure`** · `packages/agent-factory/src/task/launch.ts:295-298` · function · ×1 files · ×2 uses

```ts
export async function runnerStartFailure(what: string, root: string, logPath: string, reason?: string): Promise<FactoryError>
```

A runner of `what` that did not start from the factory root `root`: `reason`, else the error its latest start logged at `logPath`.

**`scratch`** · `packages/agent-factory/src/task/core-test-kit.ts:43` · constant · ×1 files · ×1 uses

```ts
export let scratch: string
```

**`sendCommand`** · `packages/agent-factory/src/task/launch.ts:325-342` · function · ×1 files · ×1 uses

```ts
export async function sendCommand(record: TaskRecord, message: string, env: RunnerEnv = process.env): Promise<void>
```

Starts `bun runner.ts` of the task's factory root (`taskFactoryRoot`) for `message` (`startLoggedRunner`), output appended
to the task's log, with `env` (default `process.env`) plus the lock path, the task's wave (`AGENT_VALUE.taskWave`, which the
runner pokes when it ends with the task at rest). The caller holds the task lock (`lockTask`): it passes to the
runner, which removes it when it exits.

**`sendToRestingTask`** · `packages/agent-factory/src/task/task-steps.ts:52-55` · function · ×1 files · ×1 uses

```ts
export async function sendToRestingTask(record: TaskRecord, message: string, env: RunnerEnv | undefined): Promise<void>
```

A command for a task at rest goes through a new runner; the last one must have ended first.

**`setMachine`** · `packages/agent-factory/src/task/core-test-kit.ts:53-56` · function · ×1 files · ×1 uses

```ts
export function setMachine(settings: Partial<MachineSettings>, dir = caseDir): void
```

Points this process and what it starts to a machine file in `dir` that holds `settings`, with `TEST_FOLDERS` pi-slots unless they say otherwise.

**`settleRun`** · `packages/agent-factory/src/task/ops.ts:393-404` · function · ×1 files · ×2 uses

```ts
export function settleRun(deps: OpsDeps, current: Snapshot, ended: State | undefined, aborted: boolean): boolean
```

Rests the task after its coder run ended for good: `ended` is the state the run's round steps left (undefined: none
ran or a later entry moved it), `aborted` whether the run was aborted. True when the round passed and its merge is
due: the caller starts `finishMerge`.

**`stackCommit`** · `packages/agent-factory/src/task/launch.ts:134-143` · function · ×1 files · ×1 uses

```ts
export async function stackCommit(exec: Exec, repo: string, branch: string, changes: readonly { base: string; tree: string }[]): Promise<string | null>
```

One commit on the tip of `branch` holding every passed change (`base` commit -> `tree`) merged in, in order, each
by a three-way merge from its `base`; null at the first conflict. Touches no worktree and no ref.

**`staleMapPages`** · `packages/agent-factory/src/task/map-gaps.ts:125-136` · function · ×1 files · ×1 uses

```ts
export async function staleMapPages(repositoryDir: string, paths: string[], options: StoreOptions & { commit: string }): Promise<StaleMapPages>
```

The overviews and notes the change of `paths` leaves stale in the map of `repositoryDir` at `options.commit`.

**`startLandHook`** · `packages/agent-factory/src/task/land-hook.ts:140-151` · function · ×1 files · ×1 uses

```ts
export async function startLandHook(hook: LandHook, env: RunnerEnv): Promise<void>
```

Starts the detached runner of `hook` in its repository with `env` plus `landHookEnv`, once per landing. Nothing to
run or tell (no commands, no refused push): no start.

**`startLoggedRunner`** · `packages/agent-factory/src/task/launch.ts:277-285` · function · ×1 files · ×1 uses

```ts
export async function startLoggedRunner(runner: Parameters<typeof startRunner>[0]): Promise<void>
```

`startRunner` with this start's output under a heading of its own in the log.

**`startPlanStore`** · `packages/agent-factory/src/task/core-test-kit.ts:282-284` · function · ×1 files · ×1 uses

```ts
export async function startPlanStore(repo: string): Promise<PlanState>
```

A plan store of `repo` (its own brainstorm) as the approval creates it, without its plan record.

**`startRun`** · `packages/agent-factory/src/task/ops.ts:160-166` · function · ×1 files · ×2 uses

```ts
export function startRun(deps: OpsDeps, current: Snapshot, trigger: Trigger, { conflict }: RunOpening): void
```

**`stateDraft`** · `packages/agent-factory/src/task/state.ts:385-387` · function · ×1 files · ×2 uses

```ts
export function stateDraft(state: State, round: number, reason: string): CustomEntry<"factory-state">
```

**`stateEntry`** · `packages/agent-factory/src/task/core-test-kit.ts:183` · constant · ×1 files · ×2 uses

```ts
export const stateEntry
```

The state entry of a written session: `gates` is why a started task is left `blocked`.

**`stepEntry`** · `packages/agent-factory/src/task/output-limits.ts:75-78` · function · ×1 files · ×1 uses

```ts
export function stepEntry(calls: readonly StepCall[], outputTokenCount: number): SessionEntry
```

An assistant message of one step of a thread's run, as the spans count it.

**`storedHandOver`** · `packages/agent-factory/src/task/hand-over-text.ts:12-15` · function · ×1 files · ×1 uses

```ts
export function storedHandOver(entry: Record<string, unknown>): CoderDone | null
```

The hand-over a session entry holds, null for any other entry.

**`syncDraft`** · `packages/agent-factory/src/task/worktree-sync.ts:29` · constant · ×1 files · ×1 uses

```ts
export const syncDraft
```

The message that carries `content`, what the coder must read of a sync.

**`takeCoderHandOver`** · `packages/agent-factory/src/task/coder-hand-over.ts:73-75` · function · ×1 files · ×2 uses

```ts
export function takeCoderHandOver(session: AgentSession, value: unknown): ReturnType<typeof takeHandOver>
```

Takes what a coder in its own Pi hands over, which has no tool server.

**`takesUp`** · `packages/agent-factory/src/task/coder-messages.ts:20-28` · function · ×1 files · ×1 uses

```ts
export function takesUp(task: { state: State | null; stateAt: string | null; questionMessage?: string; isWaveTask: boolean }, message: PoolMessage): boolean
```

Whether `message` waiting for the coder of a task AT REST starts a run now.
- `state` null: the task has not started, the message waits for its start. `running`: its runner died
- `stateAt`: when the task got its state (`Snapshot.at`). A message from before a cancel does not undo it; it is given
  with the next run
- `questionMessage` absent while `waiting_answer`: the question was asked before the pools, any message answers it
- A message of the wave's pool, from another coder or a reviewer, starts nothing: only the coder's partner does
- Whether the task's wave still takes work is the caller's to check

**`taskByIdOrPrefix`** · `packages/agent-factory/src/task/tasks.ts:242-245` · function · ×1 files · ×1 uses

```ts
export async function taskByIdOrPrefix(id: string): Promise<TaskRecord>
```

The record of the task whose id is `id` or starts with it, reading only the records that match; errors as `byId`.

**`taskChangedPath`** · `packages/agent-factory/src/task/tasks.ts:126-128` · function · ×1 files · ×2 uses

```ts
export function taskChangedPath(id: string): string
```

Rewritten empty after every entry of the task's log that tells its news (`signalTaskChanged`).

**`taskDiff`** · `packages/agent-factory/src/task/task-steps.ts:26-40` · function · ×1 files · ×3 uses

```ts
export async function taskDiff(record: TaskRecord, since: DiffStart = "target"): Promise<{ base: string; diff: string; paths: string[]; files: Awaited<ReturnType<typeof diffFileCounts>> }>
```

`tasks.diff`: the task's patch, its paths and its files' counts.
- Done and merged: its merge commit against that one's parent; its branch and target may be gone
- Else, also when a merged task runs again, against `taskBase`, where its reviewer's diff starts (`since` start: against the
  commit the task started on, which also shows what was merged in from its target meanwhile): its worktree with uncommitted work, without one its branch

**`taskFiles`** · `packages/agent-factory/src/task/ops.ts:187-191` · function · ×1 files · ×1 uses

```ts
export function taskFiles(deps: RecordingDeps, task: Task): Promise<TaskFiles>
```

The rules of the current run, read once per run from the task's base.

**`taskLogPath`** · `packages/agent-factory/src/task/tasks.ts:107-109` · function · ×1 files · ×1 uses

```ts
export function taskLogPath(id: string): string
```

Where the detached runner of a task writes its stdout and stderr.

**`taskSpan`** · `packages/agent-factory/src/task/task-views.ts:300-303` · function · ×1 files · ×1 uses

```ts
export function taskSpan(view: TaskView): GraphSpan
```

From its launch to its last state entry while it rests (done, cancelled or blocked, not interrupted), else open.

**`taskStart`** · `packages/agent-factory/src/task/tasks.ts:193-198` · function · ×1 files · ×1 uses

```ts
export async function taskStart(record: Pick<TaskRecord, "id">): Promise<string>
```

The task's `/factory start ...` command from `<id>.start`, sent again by a retry of a task without a state; an empty one counts as missing.

**`tasksStartingWith`** · `packages/agent-factory/src/task/tasks.ts:248-251` · function · ×1 files · ×1 uses

```ts
export async function tasksStartingWith(prefix: string): Promise<TaskRecord[]>
```

The records of the tasks whose id is `prefix` or starts with it, oldest first; a full id reads its record alone.

**`textPage`** · `packages/agent-factory/src/task/diff-pages.ts:173-175` · function · ×1 files · ×1 uses

```ts
export function textPage(text: string, part = 1, param = "part"): string
```

Part `part` (default 1) of `text`, cut at its lines; a text that fits is answered as it is. `invalid` for a part it does not have. `param`: the call's parameter for it.

**`worktreeRefusal`** · `packages/agent-factory/src/task/worktree-sync.ts:126-131` · function · ×1 files · ×1 uses

```ts
export function worktreeRefusal(tool: string, input: unknown, cwd: string): string | null
```

Why the call of `tool` with `input` must not run: it writes outside the worktree `cwd`; null when it may.

**`worktreeSection`** · `packages/agent-factory/src/task/ops.ts:132-135` · function · ×1 files · ×1 uses

```ts
export async function worktreeSection(cwd: string): Promise<string>
```

The task worktree section of the coder's context: where its work goes.
