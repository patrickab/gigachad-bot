# `packages/agent-factory/src/task`

Carries one factory task from launch through its agent's work, checks and review to the merge into its target branch.

A task is one coding agent working on its own branch towards one requested change. Waves (groups of tasks reviewed and landed together), plans and workspaces (long-lived branches and folders of agents outside the factory) land their own branches through the merge step here too, so each of them moves the target branch under the same lock and only to a commit that holds the target's current tip; a workspace may skip the gates and the queue before that, and stale file notes refuse only a task's merge.

Launching creates the branch and starts `runner.ts` as a detached process, which leases a reusable worktree and runs the agent there, so the work outlives its caller. The agent runs either in Pi, where the factory's plugin drives its rounds, or as a thread on the agent engine, where the runner drives them through `thread-task.ts`; both hosts call the shared operations in `ops.ts`. After a coder's turn `pipeline.ts` checks the change: a problem opens another round with feedback, a round without any change ends the task without a merge, a pass rests a wave's task until the wave hands it its review or lets it merge without one, and sends any other task to `merge.ts`, which queues per target, runs the merge's gates unless the same list already passed on the same state, and then moves the target; where `factory.yaml` sets `merge_batch` above 1, one gate run can cover several merges waiting in that queue, each still landing in its own turn, and if that run fails each is tested alone. How a task is doing is folded from the `factory-*` entries of its session log, while its JSON record says which repository, branch and session it belongs to. A broken environment or an exhausted limit leaves the task `blocked`. A task whose runner died while it was `running` or `merging` reads as interrupted until the next runner opens its session, which records it as `blocked`, or as merged when its merge had already landed.

## Boundaries

- Views and worktree syncs must not read the wave or plan areas themselves: their caller hands in the wave's state and the facts about the target branch
- A moved target is reported through `targetMoved` of `central/`, which starts a separate process: bringing the branches below it up to date needs code of higher areas this directory may not import, its entry process `runner.ts` excepted
- Task steps that read or change the task's wave belong to the wave area, not here, except that `runner.ts` reads the task's wave and wakes it
- The task state fold, the output limits and the commit message rules do no I/O
- A task's session log is written by the process that hosts its coder; others read it and send messages through the inbox file while a runner lives, else as the message a new runner starts with, a thread coder's tools through the outbox file

## Where to change

- Change what is checked after a coder's turn, or when the coder gets another round: `packages/agent-factory/src/task/pipeline.ts`, `packages/agent-factory/src/task/state.ts`
- Add a task state or log entry (raise the snapshot version with it): `packages/agent-factory/src/task/state.ts`, `packages/agent-factory/src/task/task-views.ts`
- Change what a message does to a task in a given state: `packages/agent-factory/src/task/launch.ts`, `packages/agent-factory/src/task/ops.ts`
- Change when a task accepts or refuses an action such as retry, cancel or remove: `packages/agent-factory/src/task/task-views.ts`
- Add a field to what a task asks for: `packages/agent-factory/src/task/task-shape.ts`
- Change what follows a lone task's landing: push, after-landing commands, sync of what lands on the target: `packages/agent-factory/src/task/land-hook.ts`, `packages/agent-factory/src/task/ops.ts`

## Parent

- [`packages/agent-factory/src/`](../src.md)

## Contents

| Name                                               | Description |
| -------------------------------------------------- | --- |
| [`commit-writer.ts`](task/commit-writer.ts.md)     | Runs a read-only agent that writes the commit message for a change no factory coder made, from its diff. |
| [`commitmsg.ts`](task/commitmsg.ts.md)             | Defines the rules for the factory's commit messages and changelog entries: format, limits, prompts, parsing, fallback. |
| [`core-test-kit.ts`](task/core-test-kit.ts.md)     | Shared test kit for the factory's process tests: temporary git repos, a scripted fake Pi agent and helpers. |
| [`gates.ts`](task/gates.ts.md)                     | Runs a repository's gate commands (checks such as tests and lint) on a worktree and decides pass, flaky or fail. |
| [`land-hook.ts`](task/land-hook.ts.md)             | Does what follows a landing on a target branch: pushes it upstream and runs the repository's after-landing commands. |
| [`launch.ts`](task/launch.ts.md)                   | Starts factory tasks in the background, sends messages to their agents, and stops or deletes them. |
| [`map-gaps.ts`](task/map-gaps.ts.md)               | Finds where a change left the repository's map outdated: missing file headers, stale overviews, stale file notes. |
| [`merge-batch.ts`](task/merge-batch.ts.md)         | Batches of the merge queue (`merge.ts`): the merge whose turn it is tests itself and the merges waiting behind it as… |
| [`merge.ts`](task/merge.ts.md)                     | Merges finished work into its target branch: commit, bring the target in, run merge gates, move the branch safely. |
| [`move-target.sh`](task/move-target.sh.md)         | Shell step that moves a target branch to a finished commit without losing uncommitted work in its checkout. |
| [`ops.ts`](task/ops.ts.md)                         | Carries out what happens to one factory task: start, retry, cancel, take a message, end a round, merge. |
| [`output-limits.ts`](task/output-limits.ts.md)     | Decides when a task's agent has written too much output and must report or stop its round. |
| [`pipeline.ts`](task/pipeline.ts.md)               | Decides what follows a coder's turn: gates, change checks, feedback round, review or merge. |
| [`review-browser.ts`](task/review-browser.ts.md)   | Runs the reviewer's browser commands, confined to the preview of the change under review. |
| [`reviewer.ts`](task/reviewer.ts.md)               | Runs the reviewer agent on a diff and turns its answer into a checked verdict. |
| [`runner.ts`](task/runner.ts.md)                   | Background process that runs a task's agent for one message in a leased worktree until the task rests. |
| [`session-inbox.ts`](task/session-inbox.ts.md)     | Reads a task's session log from outside and keeps the file queue of messages waiting for its agent. |
| [`state.ts`](task/state.ts.md)                     | Defines a task's states and log entries, rebuilds a task from its log and words the coder's feedback. |
| [`task-shape.ts`](task/task-shape.ts.md)           | Defines, validates and renders what a task asks for: one text, or change, contracts and tests. |
| [`task-steps.ts`](task/task-steps.ts.md)           | Task steps that need no wave: its diff, a command to a resting task, and the work a removal would drop. |
| [`task-views.ts`](task/task-views.ts.md)           | Builds the view of a task that clients see: state, usage, timeline and the actions it accepts now. |
| [`tasks.ts`](task/tasks.ts.md)                     | Stores the factory's list of tasks, one JSON record per task, and each task's start command and lock. |
| [`thread-task.ts`](task/thread-task.ts.md)         | Runs a task's coder or documenter as an agent thread on the engine and drives its rounds to the merge. |
| [`tool-outbox.ts`](task/tool-outbox.ts.md)         | Hands a thread coder's notes and questions to the task runner through a file, and checks both. |
| [`upstream-runner.ts`](task/upstream-runner.ts.md) | `bun upstream-runner.ts &lt;repo> &lt;branch>`: brings what other hosts landed into the local branch (`upstream.ts`) and… |
| [`upstream.ts`](task/upstream.ts.md)               | A target branch and its upstream, which other hosts land on too: first come, first served. |
| [`worktree-sync.ts`](task/worktree-sync.ts.md)     | Decides when a running coder's worktree gets its moved target, and refuses its file tools' writes outside that worktree. |

## Entry points

- [`packages/agent-factory/src/task/runner.ts`](task/runner.ts.md) — Detached runner process of a factory task, started as `bun runner.ts <taskId> ... <message>`

## Imports from

- [`packages/agent-factory/src/`](../src.md)
- [`packages/agent-factory/src/agents/`](agents.md)
- [`packages/agent-factory/src/base/`](base.md)
- [`packages/agent-factory/src/central/`](central.md)
- [`packages/agent-factory/src/pi/`](pi.md)
- [`packages/agent-factory/src/plan/`](plan.md)
- [`packages/agent-factory/src/pool/`](pool.md)
- [`packages/agent-factory/src/wave/`](wave.md)
- [`packages/harness-bridge/src/pi/`](../../harness-bridge/src/pi.md)

## Imported by

- [`packages/agent-factory/scripts/`](../scripts.md)
- [`packages/agent-factory/src/`](../src.md)
- [`packages/agent-factory/src/actions/`](actions.md)
- [`packages/agent-factory/src/agents/`](agents.md)
- [`packages/agent-factory/src/central/`](central.md)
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
| [`TaskView`](task/task-views.ts.md#interface-TaskView) | interface | ×16 | ×54 | A task as every client sees it. `running`: a live runner holds the task. | `packages/agent-factory/src/task/task-views.ts:33-109` |
| [`RunnerEnv`](base/spawn.ts.md#interface-RunnerEnv) | re-export | ×14 | ×33 | from packages/agent-factory/src/base/spawn.ts | `packages/agent-factory/src/task/launch.ts:45` |
| [`TaskRecord`](task/tasks.ts.md#interface-TaskRecord) | interface | ×14 | ×50 |  | `packages/agent-factory/src/task/tasks.ts:22-55` |
| [`isFinal`](task/state.ts.md#interface-isFinal) | constant | ×12 | ×14 |  | `packages/agent-factory/src/task/state.ts:30` |
| [`tasksWithIds`](task/tasks.ts.md#interface-tasksWithIds) | function | ×10 | ×10 | The records of the tasks `ids` by id, oldest first, reading no other; a missing or invalid one is left out. | `packages/agent-factory/src/task/tasks.ts:177-179` |
| [`readTask`](task/tasks.ts.md#interface-readTask) | function | ×8 | ×13 | The record in `&lt;id>.json`. Throws an `Error` naming the file when `id` is no task id or the file is invalid. | `packages/agent-factory/src/task/tasks.ts:133-143` |
| [`listTasks`](task/tasks.ts.md#interface-listTasks) | function | ×7 | ×8 | Every task, oldest first; only those of `repo` when given. Reads every record: with the ids known, use `tasksWithIds`,… | `packages/agent-factory/src/task/tasks.ts:171-174` |
| [`localBranchExists`](task/launch.ts.md#interface-localBranchExists) | function | ×7 | ×15 |  | `packages/agent-factory/src/task/launch.ts:47-50` |
| [`messageTask`](task/launch.ts.md#interface-messageTask) | function | ×5 | ×5 | A message for the task's coder. A live runner holds the task: one line in its inbox, which it sends to Pi as a… | `packages/agent-factory/src/task/launch.ts:351-409` |
| [`readScouts`](task/task-views.ts.md#interface-readScouts) | function | ×5 | ×6 | The scouts started for `caller`, oldest first; their sessions from the caller's agent records. | `packages/agent-factory/src/task/task-views.ts:292-306` |
| [`requireTarget`](task/launch.ts.md#interface-requireTarget) | function | ×5 | ×5 | Refuses a `branch` that does not exist in `repo` or holds no committed `factory.yaml`. | `packages/agent-factory/src/task/launch.ts:53-58` |
| [`TASK_ID_VALUE`](task/launch.ts.md#interface-TASK_ID_VALUE) | constant | ×4 | ×5 | The agent value naming a task's id in its Pi's assignment and its thread's record: hooks and tools find their task by… | `packages/agent-factory/src/task/launch.ts:36` |
| [`requireConventionalTitle`](task/commitmsg.ts.md#interface-requireConventionalTitle) | function | ×4 | ×4 | Refuses a wave or task title that is no conventional commit subject; `what` names it in the refusal. | `packages/agent-factory/src/task/commitmsg.ts:40-42` |
| [`saveDeadTaskWork`](task/merge.ts.md#interface-saveDeadTaskWork) | function | ×4 | ×4 | Saves a dead task holder's work before the pool resets or removes its folder: committed on its branch (contract… | `packages/agent-factory/src/task/merge.ts:293-306` |
| [`taskMarkdown`](task/task-shape.ts.md#interface-taskMarkdown) | function | ×4 | ×7 | The task's text as markdown: what its coder, its reviewer and every view read. | `packages/agent-factory/src/task/task-shape.ts:106-116` |
| [`writeTask`](task/tasks.ts.md#interface-writeTask) | function | ×4 | ×8 |  | `packages/agent-factory/src/task/tasks.ts:128-130` |
| [`GateStep`](task/gates.ts.md#interface-GateStep) | interface | ×3 | ×8 |  | `packages/agent-factory/src/task/gates.ts:33-45` |
| [`MergeResult`](task/merge.ts.md#interface-MergeResult) | type | ×3 | ×3 | How a merge ended. `merged`: the main branch is at the task's commit (`merge.ok`). `failed`: nothing was merged, the… | `packages/agent-factory/src/task/merge.ts:211-218` |
| [`OUTPUT_LIMIT_REASON`](task/output-limits.ts.md#interface-OUTPUT_LIMIT_REASON) | constant | ×3 | ×3 | The reason a task rests `blocked` with after its stop. | `packages/agent-factory/src/task/output-limits.ts:18` |
| [`REVIEW_BROWSER_SESSION_VALUE`](task/review-browser.ts.md#interface-REVIEW_BROWSER_SESSION_VALUE) | constant | ×3 | ×3 |  | `packages/agent-factory/src/task/review-browser.ts:23` |
| [`REVIEW_PREVIEW_URL_VALUE`](task/review-browser.ts.md#interface-REVIEW_PREVIEW_URL_VALUE) | constant | ×3 | ×3 |  | `packages/agent-factory/src/task/review-browser.ts:22` |
| [`REVIEW_SCREENSHOTS_VALUE`](task/review-browser.ts.md#interface-REVIEW_SCREENSHOTS_VALUE) | constant | ×3 | ×3 |  | `packages/agent-factory/src/task/review-browser.ts:24` |
| [`Spent`](task/state.ts.md#interface-Spent) | type | ×3 | ×4 | Wall time by key of the closed spans (ms); `since`: when the open span began. Computed while folding, never stored. A… | `packages/agent-factory/src/task/state.ts:122` |
| [`TASK_SESSION_ENV`](task/session-inbox.ts.md#interface-TASK_SESSION_ENV) | constant | ×3 | ×3 | Set to `1` in the environment of the Pi a runner starts: that Pi holds a task's session (`tool.ts` reads it). | `packages/agent-factory/src/task/session-inbox.ts:14` |
| [`TaskLook`](task/task-views.ts.md#interface-TaskLook) | type | ×3 | ×10 | What `taskLook` answers. | `packages/agent-factory/src/task/task-views.ts:334` |
| [`deleteTask`](task/launch.ts.md#interface-deleteTask) | function | ×3 | ×3 | Removes the task's own branch (through git), its record, its runner log, its lock and its inbox. The session file stays. | `packages/agent-factory/src/task/launch.ts:453-460` |
| [`git`](task/core-test-kit.ts.md#interface-git) | function | ×3 | ×26 |  | `packages/agent-factory/src/task/core-test-kit.ts:592-594` |
| [`liveRunners`](task/launch.ts.md#interface-liveRunners) | function | ×3 | ×3 | The task's live runner: the holder of its lock (`lockRunner`), named by the task's session id; as a list. | `packages/agent-factory/src/task/launch.ts:417-420` |
| [`messageText`](task/state.ts.md#interface-messageText) | function | ×3 | ×3 | The text parts of a message's content (a string, or parts of which only `text` ones count), joined by newlines. | `packages/agent-factory/src/task/state.ts:331-335` |
| [`refusal`](task/task-views.ts.md#interface-refusal) | function | ×3 | ×3 | Why the task refuses `action`, null when it takes it: the one check of each task action, which its handler throws and… | `packages/agent-factory/src/task/task-views.ts:417-446` |
| [`runGates`](task/gates.ts.md#interface-runGates) | function | ×3 | ×3 | Runs the gates of `list` on `tree` up to the first failing one; a run with a step leaves its gate fact. | `packages/agent-factory/src/task/gates.ts:213-223` |
| [`selectionText`](task/gates.ts.md#interface-selectionText) | function | ×3 | ×3 | A selection for reading: `12/103` or `all: &lt;reason>`. | `packages/agent-factory/src/task/gates.ts:72-74` |
| [`sessionSummary`](task/task-views.ts.md#interface-sessionSummary) | function | ×3 | ×3 | The summary of the session (none: empty), from `cachedSummary`. | `packages/agent-factory/src/task/task-views.ts:243-245` |
| [`stopRunners`](task/launch.ts.md#interface-stopRunners) | function | ×3 | ×3 | Ends the task's runners (SIGTERM: the runner aborts its run and frees its pi-slot). | `packages/agent-factory/src/task/launch.ts:423-425` |
| [`tagInGroup`](task/tasks.ts.md#interface-tagInGroup) | function | ×3 | ×3 | Whether `tag` is `group` or lies under it: `a` holds `a/b`, not `ab`. | `packages/agent-factory/src/task/tasks.ts:72-74` |
| [`taskLook`](task/task-views.ts.md#interface-taskLook) | function | ×3 | ×6 | The task as clients see it, its coder's own usage (no reviews, no scouts; null: unknown, its session file missing while… | `packages/agent-factory/src/task/task-views.ts:341-395` |
| [`CHANGELOG_FORMAT`](task/commitmsg.ts.md#interface-CHANGELOG_FORMAT) | constant | ×2 | ×2 | What a changelog entry holds, for every writer of one: the coder, the committer, the wave's orchestrator and a… | `packages/agent-factory/src/task/commitmsg.ts:53-57` |
| [`CONFLICT_TASKS`](task/state.ts.md#interface-CONFLICT_TASKS) | constant | ×2 | ×2 | How many conflict rounds in a row a task gets, and conflict tasks (`conflict-&lt;n>`) a wave; the next conflict blocks it. | `packages/agent-factory/src/task/state.ts:387` |
| [`CommitMessage`](task/commitmsg.ts.md#interface-CommitMessage) | interface | ×2 | ×4 |  | `packages/agent-factory/src/task/commitmsg.ts:27-33` |
| [`FailedGateRun`](task/merge.ts.md#interface-FailedGateRun) | type | ×2 | ×2 | The gate run of a failed merge gate: its `failing` step is set. | `packages/agent-factory/src/task/merge.ts:198` |
| [`GateData`](task/state.ts.md#interface-GateData) | type | ×2 | ×2 | A gate step of a round (`gates`), a merge (`merge_gates`) or an `after_merge` hook, as the session stores it. | `packages/agent-factory/src/task/state.ts:74` |
| [`INFRA_EXIT`](task/state.ts.md#interface-INFRA_EXIT) | constant | ×2 | ×2 | Exit code of a hook or gate whose environment is broken (missing packages, tools, services): not the coder's to fix. | `packages/agent-factory/src/task/state.ts:393` |
| [`MergeIntentData`](task/state.ts.md#interface-MergeIntentData) | interface | ×2 | ×4 | Written right before the step of a merge that cannot be undone, so a session that dies during it can tell on resume… | `packages/agent-factory/src/task/state.ts:99-102` |
| [`REVIEW_DIFF_ENV`](task/reviewer.ts.md#interface-REVIEW_DIFF_ENV) | constant | ×2 | ×2 |  | `packages/agent-factory/src/task/reviewer.ts:25` |
| [`ReviewerRun`](task/reviewer.ts.md#interface-ReviewerRun) | interface | ×2 | ×3 |  | `packages/agent-factory/src/task/reviewer.ts:198-214` |
| [`STUB_PREFIX`](task/reviewer.ts.md#interface-STUB_PREFIX) | constant | ×2 | ×2 | How an earlier review's tool result reaches the reviewer's model (`pi/reviewer-tool.ts`). | `packages/agent-factory/src/task/reviewer.ts:29` |
| [`SessionSummary`](task/task-views.ts.md#interface-SessionSummary) | interface | ×2 | ×3 | What a task's session file says (`sessionSummary`): a function of its content only. `usage` unrounded. | `packages/agent-factory/src/task/task-views.ts:138-159` |
| [`SquashLanding`](task/merge.ts.md#interface-SquashLanding) | interface | ×2 | ×2 |  | `packages/agent-factory/src/task/merge.ts:190-195` |
| [`StructuredBody`](task/task-shape.ts.md#interface-StructuredBody) | type | ×2 | ×2 | A task as fields, as stored: every list present. | `packages/agent-factory/src/task/task-shape.ts:23-27` |
| [`TASK_BODY_PROPERTIES`](task/task-shape.ts.md#interface-TASK_BODY_PROPERTIES) | constant | ×2 | ×2 | pi-schema properties of a task's body, shared by every action and tool that writes a task. | `packages/agent-factory/src/task/task-shape.ts:121-140` |
| [`TASK_ENTRY`](task/core-test-kit.ts.md#interface-TASK_ENTRY) | constant | ×2 | ×3 |  | `packages/agent-factory/src/task/core-test-kit.ts:751` |
| [`TASK_WAVE_ENV`](task/launch.ts.md#interface-TASK_WAVE_ENV) | constant | ×2 | ×2 | The env var naming a wave task's wave to its runner, which pokes that wave when it ends with the task at rest. | `packages/agent-factory/src/task/launch.ts:34` |
| [`Task`](task/state.ts.md#interface-Task) | interface | ×2 | ×2 |  | `packages/agent-factory/src/task/state.ts:57-66` |
| [`TaskActionName`](task/task-views.ts.md#interface-TaskActionName) | type | ×2 | ×1 |  | `packages/agent-factory/src/task/task-views.ts:119` |
| [`TaskWave`](task/task-views.ts.md#interface-TaskWave) | type | ×2 | ×4 | What a task's view reads of its wave, read by its caller (the wave tier's `taskWave`): null outside one, `removed` when… | `packages/agent-factory/src/task/task-views.ts:135` |
| [`TimelineEntry`](task/task-views.ts.md#interface-TimelineEntry) | interface | ×2 | ×3 | `coder`/`user` data is `{text}`; the others carry the `factory-*` entry's data unchanged. | `packages/agent-factory/src/task/task-views.ts:124-128` |
| [`agreedCommitMessage`](task/commitmsg.ts.md#interface-agreedCommitMessage) | function | ×2 | ×2 | The message a user agreed to: a title of any form, then optionally a blank line and a body of any form. Trailing… | `packages/agent-factory/src/task/commitmsg.ts:114-125` |
| [`approvedFrom`](task/state.ts.md#interface-approvedFrom) | function | ×2 | ×2 | `approved` is never the reviewer's own claim: it follows from the severities. Only a blocker or major finding rejects. | `packages/agent-factory/src/task/state.ts:402-404` |
| [`checkTaskBody`](task/task-shape.ts.md#interface-checkTaskBody) | function | ×2 | ×2 | The body of `raw` checked and normalised; `where` starts every error (e.g. "tasks[0]"). | `packages/agent-factory/src/task/task-shape.ts:77-94` |
| [`decideAsk`](task/tool-outbox.ts.md#interface-decideAsk) | function | ×2 | ×2 | Checks a coder's ask against its task's state: only a running task's coder asks, a structured ask must be valid. | `packages/agent-factory/src/task/tool-outbox.ts:52-61` |
| [`decideNote`](task/tool-outbox.ts.md#interface-decideNote) | function | ×2 | ×2 | Checks a coder's note against its task's state (`snapshot`) and record (`task`, used by a handover only). | `packages/agent-factory/src/task/tool-outbox.ts:35-49` |
| [`droppedWork`](task/task-steps.ts.md#interface-droppedWork) | function | ×2 | ×3 | What removing the task would drop; refused (detail `force`) without `force` when that is anything. `landed`: its… | `packages/agent-factory/src/task/task-steps.ts:47-56` |
| [`failingTests`](task/gates.ts.md#interface-failingTests) | function | ×2 | ×2 | The failing test names in a run's output, at most `MAX_NAMES`, in order and without repeats. | `packages/agent-factory/src/task/gates.ts:145-156` |
| [`gateStepPassed`](task/gates.ts.md#interface-gateStepPassed) | function | ×2 | ×4 | Whether a gate step passed: exit 0, not killed. | `packages/agent-factory/src/task/gates.ts:252-254` |
| [`isResting`](task/state.ts.md#interface-isResting) | constant | ×2 | ×2 |  | `packages/agent-factory/src/task/state.ts:28` |
| [`lastFactoryState`](task/session-inbox.ts.md#interface-lastFactoryState) | function | ×2 | ×2 | The data of the last `factory-state` entry of the session file, `undefined` before the first. | `packages/agent-factory/src/task/session-inbox.ts:28-30` |
| [`launchTask`](task/launch.ts.md#interface-launchTask) | function | ×2 | ×2 |  | `packages/agent-factory/src/task/launch.ts:181-256` |
| [`lockTask`](task/tasks.ts.md#interface-lockTask) | function | ×2 | ×2 | Takes the task's lock for this process. Throws a `busy` FactoryError of one sentence while a live process holds it. | `packages/agent-factory/src/task/tasks.ts:219-221` |
| [`minorFindings`](task/state.ts.md#interface-minorFindings) | function | ×2 | ×2 |  | `packages/agent-factory/src/task/state.ts:76-78` |
| [`moveBranch`](task/merge.ts.md#interface-moveBranch) | function | ×2 | ×2 | Moves `branch` to `commit` under the merge lock (`MOVE_TARGET_SCRIPT`); exit `TARGET_MOVED_EXIT` when the branch moved… | `packages/agent-factory/src/task/merge.ts:883-887` |
| [`needsAttention`](task/task-views.ts.md#interface-needsAttention) | function | ×2 | ×2 | It rests and waits for someone: every resting state but `done`. | `packages/agent-factory/src/task/task-views.ts:457-459` |
| [`passed`](task/state.ts.md#interface-passed) | function | ×2 | ×2 |  | `packages/agent-factory/src/task/state.ts:397-399` |
| [`rebuild`](task/state.ts.md#interface-rebuild) | function | ×2 | ×3 | The task of a session branch, or undefined when the branch holds no `factory-task` entry. Unknown `factory-*` entries… | `packages/agent-factory/src/task/state.ts:315-323` |
| [`removeHome`](task/core-test-kit.ts.md#interface-removeHome) | function | ×2 | ×2 | Stops every process whose command line holds `home` (a unique temporary directory), then removes it. | `packages/agent-factory/src/task/core-test-kit.ts:559-584` |
| [`runReviewer`](task/reviewer.ts.md#interface-runReviewer) | function | ×2 | ×2 | One run of a reviewer child: the diff behind `read_diff`, the verdict read from its events. | `packages/agent-factory/src/task/reviewer.ts:227-260` |
| [`scoutLastFacts`](task/task-views.ts.md#interface-scoutLastFacts) | function | ×2 | ×2 | The end of each scout that ended, by agent handle. | `packages/agent-factory/src/task/task-views.ts:309-311` |
| [`stackCommit`](task/launch.ts.md#interface-stackCommit) | function | ×2 | ×2 | One commit on the tip of `branch` holding every passed change (`base` commit -> `tree`) merged in, in order, each by a… | `packages/agent-factory/src/task/launch.ts:125-134` |
| [`stopPiSlotHosts`](task/core-test-kit.ts.md#interface-stopPiSlotHosts) | function | ×2 | ×2 | Stops the host of every pi-slot and reading folder of the test's home: a host keeps the environment of the case that… | `packages/agent-factory/src/task/core-test-kit.ts:510-519` |
| [`summarize`](task/task-views.ts.md#interface-summarize) | function | ×2 | ×2 | The plugin's reducer (`rebuild`), and what no custom entry holds: usage, the coder's last message and the handoff of… | `packages/agent-factory/src/task/task-views.ts:190-230` |
| [`taskLastFacts`](task/task-views.ts.md#interface-taskLastFacts) | function | ×2 | ×2 | The last fact its records hold of each run of the task, by agent handle: its coder's last state entry, its scouts' ends. | `packages/agent-factory/src/task/task-views.ts:314-317` |
| [`taskLockPath`](task/tasks.ts.md#interface-taskLockPath) | function | ×2 | ×2 |  | `packages/agent-factory/src/task/tasks.ts:107-109` |
| [`taskTimeline`](task/task-views.ts.md#interface-taskTimeline) | function | ×2 | ×2 | The task's entries after the cursor `since` (0: from the start), oldest first; `next` is the cursor behind them. | `packages/agent-factory/src/task/task-views.ts:543-550` |
| [`tasksDir`](task/tasks.ts.md#interface-tasksDir) | function | ×2 | ×3 |  | `packages/agent-factory/src/task/tasks.ts:86-88` |
| [`tasksIn`](task/task-views.ts.md#interface-tasksIn) | function | ×2 | ×2 | The tasks of `repo` (every repository's without), only those in the tag group `tag` when given. | `packages/agent-factory/src/task/task-views.ts:573-576` |
| [`testFiles`](task/task-shape.ts.md#interface-testFiles) | function | ×2 | ×2 | The repository paths of the test files `task` names under `kinds`, each once; none for a text task or a `ui` test. | `packages/agent-factory/src/task/task-shape.ts:34-39` |
| [`until`](task/core-test-kit.ts.md#interface-until) | function | ×2 | ×2 |  | `packages/agent-factory/src/task/core-test-kit.ts:643-649` |
| [`verdictEnding`](task/reviewer.ts.md#interface-verdictEnding) | function | ×2 | ×3 | How the reviewer finishes: on an engine thread with its handoff, on Pi with the verdict tool. | `packages/agent-factory/src/task/reviewer.ts:194-196` |
| [`BROWSER_COMMANDS`](task/review-browser.ts.md#interface-BROWSER_COMMANDS) | constant | ×1 | ×2 |  | `packages/agent-factory/src/task/review-browser.ts:57` |
| [`CHECKOUT_RESET_EXIT`](task/merge.ts.md#interface-CHECKOUT_RESET_EXIT) | constant | ×1 | ×1 | Exit code of `move-target.sh` when the checkout's uncommitted changes did not apply back: it was reset, nothing moved. | `packages/agent-factory/src/task/merge.ts:115` |
| [`COMMIT_BODY_MAX_CHARS`](task/commitmsg.ts.md#interface-COMMIT_BODY_MAX_CHARS) | constant | ×1 | ×1 | The longest commit body taken from any of them: it goes to `git commit -m` as one argument. | `packages/agent-factory/src/task/commitmsg.ts:22` |
| [`COMMIT_BODY_MAX_LINES`](task/commitmsg.ts.md#interface-COMMIT_BODY_MAX_LINES) | constant | ×1 | ×1 |  | `packages/agent-factory/src/task/commitmsg.ts:23` |
| [`COMMIT_MESSAGE_FORMAT`](task/commitmsg.ts.md#interface-COMMIT_MESSAGE_FORMAT) | constant | ×1 | ×1 | The message format `parseCommitMessage` reads, as a model is asked for it: the coder and the committer role. | `packages/agent-factory/src/task/commitmsg.ts:60-64` |
| [`COMMIT_TITLE_MAX_CHARS`](task/commitmsg.ts.md#interface-COMMIT_TITLE_MAX_CHARS) | constant | ×1 | ×1 | The longest commit title taken from a coder, the committer or an agreed message. | `packages/agent-factory/src/task/commitmsg.ts:20` |
| [`ChangelogEntry`](task/merge.ts.md#interface-ChangelogEntry) | type | ×1 | ×1 | A changelog entry of a landing; `commit`: the one it names (a plan's wave), absent: the landing commit. | `packages/agent-factory/src/task/merge.ts:188` |
| [`CommitAsk`](task/ops.ts.md#interface-CommitAsk) | type | ×1 | ×1 | The commit message ask of a passed round awaiting the coder's answer: the state it passed into, the tree that passed. | `packages/agent-factory/src/task/ops.ts:111` |
| [`ContractRef`](task/task-shape.ts.md#interface-ContractRef) | type | ×1 | ×2 | What the task builds against: a contract of the plan, or one fact of it. | `packages/agent-factory/src/task/task-shape.ts:19` |
| [`ContractStamp`](task/tasks.ts.md#interface-ContractStamp) | type | ×1 | ×4 | A contract as a task saw it: the hash of the whole and of each fact (by its path in the store). | `packages/agent-factory/src/task/tasks.ts:58` |
| [`DONE_REFUSAL`](task/launch.ts.md#interface-DONE_REFUSAL) | constant | ×1 | ×1 | A done task of a wave takes no message: more work for the wave is `waves.add`; a cancelled one keeps what it did. | `packages/agent-factory/src/task/launch.ts:336` |
| [`EntryData`](task/state.ts.md#interface-EntryData) | interface | ×1 | ×1 | The data of each `custom` entry the extension writes, by its `customType`. | `packages/agent-factory/src/task/state.ts:203-219` |
| [`EntryType`](task/state.ts.md#interface-EntryType) | type | ×1 | ×1 |  | `packages/agent-factory/src/task/state.ts:221` |
| [`GIT_ENV`](task/core-test-kit.ts.md#interface-GIT_ENV) | constant | ×1 | ×3 | The git identity and config every fixture runs git with. | `packages/agent-factory/src/task/core-test-kit.ts:420-427` |
| [`GateRecord`](task/gates.ts.md#interface-GateRecord) | type | ×1 | ×1 | Whose gate run it is, as its gate fact names it (contract run-facts). With `merges` (a batch) `kind` stays that of the… | `packages/agent-factory/src/task/gates.ts:87` |
| [`IndexedTask`](task/tasks.ts.md#interface-IndexedTask) | type | ×1 | ×7 | A line of the task index: the fields of a record that never change after its first write. | `packages/agent-factory/src/task/tasks.ts:61` |
| [`KILLED_EXIT`](task/state.ts.md#interface-KILLED_EXIT) | constant | ×1 | ×1 | The exit a gate fact holds for a step a signal ended. | `packages/agent-factory/src/task/state.ts:395` |
| [`LandHookEnd`](task/land-hook.ts.md#interface-LandHookEnd) | interface | ×1 | ×2 |  | `packages/agent-factory/src/task/land-hook.ts:58-65` |
| [`LaunchInput`](task/launch.ts.md#interface-LaunchInput) | interface | ×1 | ×1 |  | `packages/agent-factory/src/task/launch.ts:136-179` |
| [`MERGE_ATTEMPTS`](task/merge.ts.md#interface-MERGE_ATTEMPTS) | constant | ×1 | ×1 | How often a merge brings the main branch in and runs its gates, again when that or the merged branch moved meanwhile. | `packages/agent-factory/src/task/merge.ts:117` |
| [`MergeInput`](task/merge.ts.md#interface-MergeInput) | interface | ×1 | ×2 |  | `packages/agent-factory/src/task/merge.ts:133-185` |
| [`MergeOutcome`](task/merge.ts.md#interface-MergeOutcome) | interface | ×1 | ×1 |  | `packages/agent-factory/src/task/merge.ts:220-223` |
| [`MergedTask`](task/merge.ts.md#interface-MergedTask) | type | ×1 | ×1 | A task as `mergeTask` takes it, also a wave or a plan landing: its agents play no part in a merge. | `packages/agent-factory/src/task/merge.ts:94` |
| [`MessageRoute`](task/ops.ts.md#interface-MessageRoute) | type | ×1 | ×2 | What a message to the task does, by its state; the host applies it in its own way: | `packages/agent-factory/src/task/ops.ts:207-213` |
| [`OUTPUT_STOP_REFUSAL`](task/output-limits.ts.md#interface-OUTPUT_STOP_REFUSAL) | constant | ×1 | ×1 | Why a tool call after the stop is refused. | `packages/agent-factory/src/task/output-limits.ts:20` |
| [`OpResult`](task/ops.ts.md#interface-OpResult) | type | ×1 | ×2 |  | `packages/agent-factory/src/task/ops.ts:60` |
| [`OpsDeps`](task/ops.ts.md#interface-OpsDeps) | interface | ×1 | ×2 | The session state and the Pi capabilities the operations use. | `packages/agent-factory/src/task/ops.ts:81-108` |
| [`PushOutcome`](task/land-hook.ts.md#interface-PushOutcome) | interface | ×1 | ×1 | What a push of a landing or of a plan's central branch did. | `packages/agent-factory/src/task/land-hook.ts:51-56` |
| [`REVIEW_WORKSPACE_ENV`](task/reviewer.ts.md#interface-REVIEW_WORKSPACE_ENV) | constant | ×1 | ×2 | The workspace a workspace's reviewer works for: the owner of the folders it borrows. | `packages/agent-factory/src/task/reviewer.ts:27` |
| [`RUNNER_START_WAIT_MS`](task/launch.ts.md#interface-RUNNER_START_WAIT_MS) | constant | ×1 | ×1 | How long a start, or a cancel or retry of an interrupted task, waits for its runner to write a state or end; a wave's… | `packages/agent-factory/src/task/launch.ts:43` |
| [`ReviewData`](task/state.ts.md#interface-ReviewData) | interface | ×1 | ×1 |  | `packages/agent-factory/src/task/state.ts:80-93` |
| [`ReviewStatus`](task/state.ts.md#interface-ReviewStatus) | type | ×1 | ×1 |  | `packages/agent-factory/src/task/state.ts:33` |
| [`SNAPSHOT_VERSION`](task/state.ts.md#interface-SNAPSHOT_VERSION) | constant | ×1 | ×1 | The shape of `Snapshot` in a cached session summary (`cache/sessions`): a cache of another version is read again. Raise… | `packages/agent-factory/src/task/state.ts:135` |
| [`STATUS_KEY`](task/ops.ts.md#interface-STATUS_KEY) | constant | ×1 | ×1 | Shows what the pipeline does: set while a round, a review or a merge runs. | `packages/agent-factory/src/task/ops.ts:56` |
| [`SYNC_MESSAGE_TYPE`](task/worktree-sync.ts.md#interface-SYNC_MESSAGE_TYPE) | constant | ×1 | ×1 | Custom type of the message that tells the coder of a sync of its worktree. | `packages/agent-factory/src/task/worktree-sync.ts:23` |
| [`ScoutRead`](task/task-views.ts.md#interface-ScoutRead) | type | ×1 | ×4 | A scout's view, its own usage (contract runs: null once it began running without a session file), the tokens its… | `packages/agent-factory/src/task/task-views.ts:289` |
| [`SessionEntry`](task/output-limits.ts.md#interface-SessionEntry) | type | ×1 | ×1 |  | `packages/agent-factory/src/task/output-limits.ts:26` |
| [`Snapshot`](task/state.ts.md#interface-Snapshot) | interface | ×1 | ×1 | What the extension knows about its task: rebuilt from the session's entries, updated with every entry it writes. | `packages/agent-factory/src/task/state.ts:138-192` |
| [`StateData`](task/state.ts.md#interface-StateData) | interface | ×1 | ×1 |  | `packages/agent-factory/src/task/state.ts:112-116` |
| [`TARGET_MOVED_EXIT`](task/merge.ts.md#interface-TARGET_MOVED_EXIT) | constant | ×1 | ×1 | Exit code of `move-target.sh` when the branch moved past the base of the commit it was to move to: read again and retry. | `packages/agent-factory/src/task/merge.ts:113` |
| [`TaskAgents`](task/state.ts.md#interface-TaskAgents) | interface | ×1 | ×1 | A task's launches, written once by `launchTask`: they do not change between rounds. | `packages/agent-factory/src/task/state.ts:36-38` |
| [`TaskBody`](task/task-shape.ts.md#interface-TaskBody) | type | ×1 | ×2 |  | `packages/agent-factory/src/task/task-shape.ts:28` |
| [`TestSelection`](task/gates.ts.md#interface-TestSelection) | type | ×1 | ×1 | What a step said it ran: `selected` of `total` test files, or every test for `all`, the reason. | `packages/agent-factory/src/task/gates.ts:48` |
| [`TextBody`](task/task-shape.ts.md#interface-TextBody) | type | ×1 | ×1 | A task as one text: the supervisor's, the reviewer's fix, the factory's own (conflict, minors). | `packages/agent-factory/src/task/task-shape.ts:21` |
| [`TimelineKind`](task/task-views.ts.md#interface-TimelineKind) | type | ×1 | ×0 |  | `packages/agent-factory/src/task/task-views.ts:121` |
| [`appendOutbox`](task/tool-outbox.ts.md#interface-appendOutbox) | function | ×1 | ×2 |  | `packages/agent-factory/src/task/tool-outbox.ts:72-75` |
| [`applyEntry`](task/state.ts.md#interface-applyEntry) | function | ×1 | ×2 |  | `packages/agent-factory/src/task/state.ts:309-312` |
| [`askSupervisor`](task/ops.ts.md#interface-askSupervisor) | function | ×1 | ×1 | The coder's question to the supervisor (`factory_ask_supervisor`): the task rests in `waiting_answer` until the next… | `packages/agent-factory/src/task/ops.ts:151-154` |
| [`askTurnRefusal`](task/tool-outbox.ts.md#interface-askTurnRefusal) | function | ×1 | ×1 | Why an ask that is otherwise fine could not end the turn; null when it can. `callCount`: the calls of its message. | `packages/agent-factory/src/task/tool-outbox.ts:64-68` |
| [`blockingGates`](task/gates.ts.md#interface-blockingGates) | function | ×1 | ×1 | The gates of a lone task's merge: `task_gates` alone where the repository keeps `gates` out of it and has any. | `packages/agent-factory/src/task/gates.ts:226-229` |
| [`boundaryDrafts`](task/output-limits.ts.md#interface-boundaryDrafts) | function | ×1 | ×1 | The messages due at a step boundary of a running agent. `goesOn`: another model request follows anyway. A report is… | `packages/agent-factory/src/task/output-limits.ts:91-98` |
| [`boundarySync`](task/worktree-sync.ts.md#interface-boundarySync) | function | ×1 | ×1 | Merges the mainBranch's tip into the worktree `cwd` of a running coder's `task`; the text the coder must read of it,… | `packages/agent-factory/src/task/worktree-sync.ts:32-39` |
| [`cachedSummary`](task/task-views.ts.md#interface-cachedSummary) | function | ×1 | ×1 | What `summarizeEntries` makes of the session's entries (none: of an empty list), run again only when its file's size or… | `packages/agent-factory/src/task/task-views.ts:255-286` |
| [`callsTool`](task/output-limits.ts.md#interface-callsTool) | function | ×1 | ×1 | Whether the entry is an assistant message calling one of `tools`. | `packages/agent-factory/src/task/output-limits.ts:41-44` |
| [`caseDigits`](task/core-test-kit.ts.md#interface-caseDigits) | constant | ×1 | ×2 | `n` as the last group of an id: 12 digits. | `packages/agent-factory/src/task/core-test-kit.ts:403` |
| [`caseSerial`](task/core-test-kit.ts.md#interface-caseSerial) | constant | ×1 | ×5 | The running test's serial, 1 and up; 0 outside a `caseTests` body. | `packages/agent-factory/src/task/core-test-kit.ts:400` |
| [`caseTests`](task/core-test-kit.ts.md#interface-caseTests) | function | ×1 | ×2 | A `test` whose body (after `setup`, when given) runs in a scope of its own. | `packages/agent-factory/src/task/core-test-kit.ts:406-417` |
| [`changelogText`](task/commitmsg.ts.md#interface-changelogText) | function | ×1 | ×1 | The changelog entry of a change committed with `message`: the one written for it, else its body. | `packages/agent-factory/src/task/commitmsg.ts:89-91` |
| [`closeSpan`](task/state.ts.md#interface-closeSpan) | function | ×1 | ×4 | Closes the open span at `at` and counts it for `key`. | `packages/agent-factory/src/task/state.ts:125-127` |
| [`commitMessageFallback`](task/commitmsg.ts.md#interface-commitMessageFallback) | function | ×1 | ×2 | The message of a task whose title is used as it is: a conventional title, or the fallback of an invalid answer. | `packages/agent-factory/src/task/commitmsg.ts:45-47` |
| [`commitText`](task/commitmsg.ts.md#interface-commitText) | function | ×1 | ×1 | The message as `git commit -m` takes it. | `packages/agent-factory/src/task/commitmsg.ts:128-130` |
| [`conflictMessage`](task/ops.ts.md#interface-conflictMessage) | function | ×1 | ×1 | The feedback message of a `conflict` round that opens a run. | `packages/agent-factory/src/task/ops.ts:124-126` |
| [`copyRepoTemplate`](task/core-test-kit.ts.md#interface-copyRepoTemplate) | function | ×1 | ×1 | Makes `repo` as `build` does, which gets an empty repo with `main` unborn. The process's first call per `key` builds,… | `packages/agent-factory/src/task/core-test-kit.ts:604-618` |
| [`createWorktree`](task/launch.ts.md#interface-createWorktree) | function | ×1 | ×1 | The new worktree's path. A failure removes what the attempt left (a worktree on `name`, the branch `name`). | `packages/agent-factory/src/task/launch.ts:89-106` |
| [`currentTasks`](task/task-views.ts.md#interface-currentTasks) | function | ×1 | ×1 | Those of `records` in the default listing: unfinished, of a wave in `listedWaveIds`, or outside waves and ended within… | `packages/agent-factory/src/task/task-views.ts:556-560` |
| [`endRound`](task/ops.ts.md#interface-endRound) | function | ×1 | ×1 | The steps of the round a coder run ended, not aborted: `stopReason` blocks it as it is (an agent error, the output… | `packages/agent-factory/src/task/ops.ts:327-352` |
| [`fakeRecord`](task/core-test-kit.ts.md#interface-fakeRecord) | function | ×1 | ×1 |  | `packages/agent-factory/src/task/core-test-kit.ts:730-745` |
| [`finishMerge`](task/ops.ts.md#interface-finishMerge) | function | ×1 | ×1 | The merge of a task in `merging`, with the entries it ends in. Started without being awaited, from `agent_settled`… | `packages/agent-factory/src/task/ops.ts:392-412` |
| [`followUpMessages`](task/state.ts.md#interface-followUpMessages) | function | ×1 | ×1 | The user's messages to the task of a session branch after its request, in order: the user `message` entries after the… | `packages/agent-factory/src/task/state.ts:348-368` |
| [`gatesSection`](task/reviewer.ts.md#interface-gatesSection) | function | ×1 | ×1 | The prompt lines on the gates the reviewed state passed (each step's command, time and output tail, which names a test… | `packages/agent-factory/src/task/reviewer.ts:287-292` |
| [`indexedTasks`](task/tasks.ts.md#interface-indexedTasks) | function | ×1 | ×2 | Every task's index line, in no order; reads only the records the index lacks, and adds them to it. An invalid record is… | `packages/agent-factory/src/task/tasks.ts:182-190` |
| [`innerReruns`](task/gates.ts.md#interface-innerReruns) | function | ×1 | ×1 | What the output's last line, its trailer (`rerunsTrailer`), says the step reran: `flaky` (passed then), `failing`… | `packages/agent-factory/src/task/gates.ts:119-133` |
| [`integrateTarget`](task/merge.ts.md#interface-integrateTarget) | function | ×1 | ×1 | Brings the target into the branch of `root`; the conflicting files, else null. | `packages/agent-factory/src/task/merge.ts:346-364` |
| [`isConventionalTitle`](task/commitmsg.ts.md#interface-isConventionalTitle) | function | ×1 | ×1 |  | `packages/agent-factory/src/task/commitmsg.ts:35-37` |
| [`isFactoryTurn`](task/state.ts.md#interface-isFactoryTurn) | constant | ×1 | ×1 |  | `packages/agent-factory/src/task/state.ts:29` |
| [`isOutputStopped`](task/output-limits.ts.md#interface-isOutputStopped) | function | ×1 | ×2 | Whether the stop was told in the current round: the agent's tool calls are refused and its round ends blocked. | `packages/agent-factory/src/task/output-limits.ts:63-65` |
| [`isTaskTag`](task/tasks.ts.md#interface-isTaskTag) | function | ×1 | ×1 |  | `packages/agent-factory/src/task/tasks.ts:67-69` |
| [`landHooksDir`](task/land-hook.ts.md#interface-landHooksDir) | constant | ×1 | ×1 |  | `packages/agent-factory/src/task/land-hook.ts:76` |
| [`landHooksOf`](task/land-hook.ts.md#interface-landHooksOf) | function | ×1 | ×1 | The hooks `origin` declared, read once: a hook that ends meanwhile cannot be missed by both answers. | `packages/agent-factory/src/task/land-hook.ts:208-219` |
| [`lastActivity`](task/task-views.ts.md#interface-lastActivity) | function | ×1 | ×1 | When the session's agent last did something (epoch ms), null before anything: the last write of a Pi session's file; of… | `packages/agent-factory/src/task/task-views.ts:401-407` |
| [`lastAssistantText`](task/commit-writer.ts.md#interface-lastAssistantText) | function | ×1 | ×1 | The last text an assistant message of a run holds, "" for none. | `packages/agent-factory/src/task/commit-writer.ts:89-92` |
| [`mergeTask`](task/merge.ts.md#interface-mergeTask) | function | ×1 | ×1 |  | `packages/agent-factory/src/task/merge.ts:889-896` |
| [`newTaskSession`](task/ops.ts.md#interface-newTaskSession) | function | ×1 | ×1 |  | `packages/agent-factory/src/task/ops.ts:119-121` |
| [`noted`](task/core-test-kit.ts.md#interface-noted) | function | ×1 | ×1 | What the fake `pi`s of this test noted of `kind`, oldest first. | `packages/agent-factory/src/task/core-test-kit.ts:384-391` |
| [`outputSpan`](task/output-limits.ts.md#interface-outputSpan) | function | ×1 | ×1 | The output tokens after the last entry `opensSpan` holds for, and whether a `toldType` message came after it. | `packages/agent-factory/src/task/output-limits.ts:49-57` |
| [`parseCommitMessage`](task/commitmsg.ts.md#interface-parseCommitMessage) | function | ×1 | ×1 | The coder's answer as a commit message, or null when it is not one: a title matching `COMMIT_TITLE_RE` of at most… | `packages/agent-factory/src/task/commitmsg.ts:99-108` |
| [`parseVerdict`](task/reviewer.ts.md#interface-parseVerdict) | function | ×1 | ×1 | A verdict in `submit_verdict`'s parameters (a thread's handoff has the same), or a string that says what is wrong with… | `packages/agent-factory/src/task/reviewer.ts:154-161` |
| [`pushLanded`](task/land-hook.ts.md#interface-pushLanded) | function | ×1 | ×1 | Pushes `commit`, landed on `branch`, to the branch's upstream; null with `push: false`. When other hosts landed… | `packages/agent-factory/src/task/land-hook.ts:156-192` |
| [`pushPlanCentral`](task/land-hook.ts.md#interface-pushPlanCentral) | function | ×1 | ×1 | Pushes `commit` as `refs/heads/&lt;branch>` to the remote of `target`'s upstream; its line is the pushed ref… | `packages/agent-factory/src/task/land-hook.ts:198-205` |
| [`readDiffText`](task/reviewer.ts.md#interface-readDiffText) | function | ×1 | ×1 | `read_diff`'s text of the diff file `json` (`{paths, patch}`): all of it, or only `paths` when given. | `packages/agent-factory/src/task/reviewer.ts:92-103` |
| [`readFactoryStates`](task/session-inbox.ts.md#interface-readFactoryStates) | function | ×1 | ×2 | The `factory-state` entries of the session file so far: how many, and the data of the last one. | `packages/agent-factory/src/task/session-inbox.ts:17-20` |
| [`record`](task/ops.ts.md#interface-record) | function | ×1 | ×1 | Appends an entry and keeps the snapshot in step with it. | `packages/agent-factory/src/task/ops.ts:129-132` |
| [`refreshTarget`](task/upstream.ts.md#interface-refreshTarget) | function | ×1 | ×1 | `MergeInput.refreshTarget` for a landing on `branch`: only fast-forwards it. A problem is logged only, the landing goes… | `packages/agent-factory/src/task/upstream.ts:124-129` |
| [`rejectingLines`](task/state.ts.md#interface-rejectingLines) | function | ×1 | ×1 | The blocker and major findings, one line each. | `packages/agent-factory/src/task/state.ts:469-474` |
| [`requireRunnerStarted`](task/launch.ts.md#interface-requireRunnerStarted) | function | ×1 | ×2 | After a command that starts the task's runner: waits until the session has more than `statesBefore` `factory-state`… | `packages/agent-factory/src/task/launch.ts:290-302` |
| [`restoreEnv`](task/core-test-kit.ts.md#interface-restoreEnv) | function | ×1 | ×1 | Sets the environment back to `saved`: a variable set since is removed. | `packages/agent-factory/src/task/core-test-kit.ts:587-590` |
| [`rests`](task/task-views.ts.md#interface-rests) | function | ×1 | ×1 | No runner lives and nothing moves the task on by itself: its state is a resting one, or it is interrupted. A task… | `packages/agent-factory/src/task/task-views.ts:452-454` |
| [`resumeAnswered`](task/ops.ts.md#interface-resumeAnswered) | function | ×1 | ×1 | The message that answers the open question: the coder continues the same round. Unlike `startRun` it opens no round… | `packages/agent-factory/src/task/ops.ts:160-163` |
| [`resumeTask`](task/ops.ts.md#interface-resumeTask) | function | ×1 | ×1 | A task the session went down under: a merge that landed is recorded, anything else ends `blocked`/`interrupted`. A… | `packages/agent-factory/src/task/ops.ts:486-499` |
| [`routeMessage`](task/ops.ts.md#interface-routeMessage) | function | ×1 | ×1 | Routes a message to the task `current`; the one place that decides it for both coder hosts. `waveId` is asked only for… | `packages/agent-factory/src/task/ops.ts:219-230` |
| [`runReviewBrowser`](task/review-browser.ts.md#interface-runReviewBrowser) | function | ×1 | ×1 | Runs one reviewer browser call on the preview; refused before agent-browser runs when it would leave it. | `packages/agent-factory/src/task/review-browser.ts:101-143` |
| [`runTaskVerb`](task/ops.ts.md#interface-runTaskVerb) | function | ×1 | ×1 | A `/factory` task verb (`args` without `/factory`): start, init, retry, cancel, reviewed. | `packages/agent-factory/src/task/ops.ts:373-385` |
| [`runnerStartFailure`](task/launch.ts.md#interface-runnerStartFailure) | function | ×1 | ×2 | A runner of `what` that did not start from the factory root `root`: `reason`, else the error its latest start logged at… | `packages/agent-factory/src/task/launch.ts:280-283` |
| [`scratch`](task/core-test-kit.ts.md#interface-scratch) | constant | ×1 | ×1 |  | `packages/agent-factory/src/task/core-test-kit.ts:429` |
| [`sendCommand`](task/launch.ts.md#interface-sendCommand) | function | ×1 | ×1 | Starts `bun runner.ts` of the task's factory root (`taskFactoryRoot`) for `message` (`startLoggedRunner`), output… | `packages/agent-factory/src/task/launch.ts:310-327` |
| [`sendToRestingTask`](task/task-steps.ts.md#interface-sendToRestingTask) | function | ×1 | ×1 | A command for a task at rest goes through a new runner; the last one must have ended first. | `packages/agent-factory/src/task/task-steps.ts:33-36` |
| [`sessionTask`](task/tasks.ts.md#interface-sessionTask) | function | ×1 | ×1 | The record of the task whose Pi session is `sessionId`. Reads every record: for a user's own Pi, which knows no task… | `packages/agent-factory/src/task/tasks.ts:205-207` |
| [`setMachine`](task/core-test-kit.ts.md#interface-setMachine) | function | ×1 | ×1 | Points this process and what it starts to a machine file in `dir` that holds `settings`, with `TEST_FOLDERS` pi-slots… | `packages/agent-factory/src/task/core-test-kit.ts:454-457` |
| [`settleRun`](task/ops.ts.md#interface-settleRun) | function | ×1 | ×1 | Rests the task after its coder run ended for good: `ended` is the state the run's round steps left (undefined: none ran… | `packages/agent-factory/src/task/ops.ts:359-370` |
| [`signalTaskChanged`](task/tasks.ts.md#interface-signalTaskChanged) | function | ×1 | ×1 | Tells watchers of `tasksDir()` to read the task again; call it once the news can be read in the task's log. Never… | `packages/agent-factory/src/task/tasks.ts:120-126` |
| [`squashSubjects`](task/merge.ts.md#interface-squashSubjects) | function | ×1 | ×1 | The subjects a squash lists: `onto..head` oldest first, without merges and stack commits (a conflict task's replaced… | `packages/agent-factory/src/task/merge.ts:451-454` |
| [`startLandHook`](task/land-hook.ts.md#interface-startLandHook) | function | ×1 | ×1 | Starts the detached runner of `hook` in its repository with `env` plus `landHookEnv`, once per landing. Nothing to run… | `packages/agent-factory/src/task/land-hook.ts:124-135` |
| [`startLoggedRunner`](task/launch.ts.md#interface-startLoggedRunner) | function | ×1 | ×1 | `startRunner` with this start's output under a heading of its own in the log. | `packages/agent-factory/src/task/launch.ts:262-270` |
| [`startPlanStore`](task/core-test-kit.ts.md#interface-startPlanStore) | function | ×1 | ×1 | A plan store of `repo` (its own brainstorm) as the approval creates it, without its plan record. | `packages/agent-factory/src/task/core-test-kit.ts:799-801` |
| [`startRun`](task/ops.ts.md#interface-startRun) | function | ×1 | ×1 |  | `packages/agent-factory/src/task/ops.ts:142-148` |
| [`stateEntry`](task/core-test-kit.ts.md#interface-stateEntry) | constant | ×1 | ×2 | The state entry of a written session: `gates` is why the fake `pi` leaves a started task `blocked`. | `packages/agent-factory/src/task/core-test-kit.ts:693` |
| [`syncDraft`](task/worktree-sync.ts.md#interface-syncDraft) | constant | ×1 | ×1 | The message that carries `content`, what the coder must read of a sync. | `packages/agent-factory/src/task/worktree-sync.ts:26` |
| [`taskByIdOrPrefix`](task/tasks.ts.md#interface-taskByIdOrPrefix) | function | ×1 | ×1 | The record of the task whose id is `id` or starts with it, reading only the records that match; errors as `byId`. | `packages/agent-factory/src/task/tasks.ts:198-202` |
| [`taskDiff`](task/task-steps.ts.md#interface-taskDiff) | function | ×1 | ×1 | `tasks.diff`: the patch of the task's branch against `base`, the commit its reviewer's diff starts at (`taskBase`), and… | `packages/agent-factory/src/task/task-steps.ts:16-26` |
| [`taskFiles`](task/ops.ts.md#interface-taskFiles) | function | ×1 | ×1 | The rules of the current run, read once per run from the task's base. | `packages/agent-factory/src/task/ops.ts:166-170` |
| [`taskLogPath`](task/tasks.ts.md#interface-taskLogPath) | function | ×1 | ×1 | Where the detached runner of a task writes its stdout and stderr. | `packages/agent-factory/src/task/tasks.ts:103-105` |
| [`taskSpan`](task/task-views.ts.md#interface-taskSpan) | function | ×1 | ×1 | From its launch to its last state entry while it rests (done, cancelled or blocked, not interrupted), else open. | `packages/agent-factory/src/task/task-views.ts:322-325` |
| [`taskStart`](task/tasks.ts.md#interface-taskStart) | function | ×1 | ×1 | The task's `/factory start ...` command, sent again by a retry of a task without a state: the record's own `start`,… | `packages/agent-factory/src/task/tasks.ts:151-156` |
| [`worktreeRefusal`](task/worktree-sync.ts.md#interface-worktreeRefusal) | function | ×1 | ×1 | Why the call of `tool` writing `paths` must not run: one lies outside the worktree `cwd`; null when it may. | `packages/agent-factory/src/task/worktree-sync.ts:80-85` |
| [`worktreeSection`](task/ops.ts.md#interface-worktreeSection) | function | ×1 | ×1 | The task worktree section of the coder's context: where its work goes. | `packages/agent-factory/src/task/ops.ts:114-117` |
| [`writeCommitMessage`](task/commit-writer.ts.md#interface-writeCommitMessage) | function | ×1 | ×1 | One run of the committer on `input.diff`: its message, the launch it ran with and the usage of its messages. | `packages/agent-factory/src/task/commit-writer.ts:56-80` |
| [`writeFakePi`](task/core-test-kit.ts.md#interface-writeFakePi) | function | ×1 | ×1 | Writes the fake `pi` into `bin` (put it first on PATH). | `packages/agent-factory/src/task/core-test-kit.ts:377-381` |
| [`writeSession`](task/core-test-kit.ts.md#interface-writeSession) | function | ×1 | ×1 |  | `packages/agent-factory/src/task/core-test-kit.ts:753-758` |
| [`writeTaskStart`](task/tasks.ts.md#interface-writeTaskStart) | function | ×1 | ×1 | Stores the `/factory start ...` command of a new task; call it before its first `writeTask`: no record exists without… | `packages/agent-factory/src/task/tasks.ts:146-148` |

**`TaskView`** · `packages/agent-factory/src/task/task-views.ts:33-109` · interface · ×16 files · ×54 uses

```ts
export interface TaskView
```

A task as every client sees it. `running`: a live runner holds the task.

**`RunnerEnv`** · `packages/agent-factory/src/task/launch.ts:45` · re-export · ×14 files · ×33 uses

Defined in [`packages/agent-factory/src/base/spawn.ts`](base/spawn.ts.md#interface-RunnerEnv)

**`TaskRecord`** · `packages/agent-factory/src/task/tasks.ts:22-55` · interface · ×14 files · ×50 uses

```ts
export interface TaskRecord
```

**`isFinal`** · `packages/agent-factory/src/task/state.ts:30` · constant · ×12 files · ×14 uses

```ts
export const isFinal
```

**`tasksWithIds`** · `packages/agent-factory/src/task/tasks.ts:177-179` · function · ×10 files · ×10 uses

```ts
export async function tasksWithIds(ids: readonly string[]): Promise<Map<string, TaskRecord>>
```

The records of the tasks `ids` by id, oldest first, reading no other; a missing or invalid one is left out.

**`readTask`** · `packages/agent-factory/src/task/tasks.ts:133-143` · function · ×8 files · ×13 uses

```ts
export async function readTask(id: string): Promise<TaskRecord>
```

The record in `<id>.json`. Throws an `Error` naming the file when `id` is no task id or the file is invalid.

**`listTasks`** · `packages/agent-factory/src/task/tasks.ts:171-174` · function · ×7 files · ×8 uses

```ts
export async function listTasks(repo?: string): Promise<TaskRecord[]>
```

Every task, oldest first; only those of `repo` when given. Reads every record: with the ids known, use `tasksWithIds`, to choose them by origin, wave or repo `indexedTasks`.

**`localBranchExists`** · `packages/agent-factory/src/task/launch.ts:47-50` · function · ×7 files · ×15 uses

```ts
export async function localBranchExists(repo: string, branch: string): Promise<boolean>
```

**`messageTask`** · `packages/agent-factory/src/task/launch.ts:351-409` · function · ×5 files · ×5 uses

```ts
export async function messageTask(record: TaskRecord, text: string, env?: RunnerEnv): Promise<void>
```

A message for the task's coder. A live runner holds the task: one line in its inbox, which it sends to Pi as a
follow-up. A runner that closed its run before the line came ends without sending it, so this waits until the
line is sent or the runner is gone, and then delivers it itself. With no runner (at rest, interrupted, or ended with
lines unsent): takes the task lock and starts a runner with `env` and the first unsent inbox line as its prompt, else
`text`, the lock handed to it; that runner sends the lines after it. While the task merges the runner sends nothing but
keeps Pi open for a line it holds, so a line already in the inbox is left there and the call returns. Refuses
(`refused`, one sentence) while the task merges (line not yet appended), before it has a state, or when it is final
(a line appended meanwhile is taken back), a `busy` FactoryError while another holds its lock; a line already
appended is never refused, it goes with the next runner. A done task outside a wave is not final here: it runs again.

**`readScouts`** · `packages/agent-factory/src/task/task-views.ts:292-306` · function · ×5 files · ×6 uses

```ts
export async function readScouts(caller: AgentCaller): Promise<ScoutRead[]>
```

The scouts started for `caller`, oldest first; their sessions from the caller's agent records.

**`requireTarget`** · `packages/agent-factory/src/task/launch.ts:53-58` · function · ×5 files · ×5 uses

```ts
export async function requireTarget(repo: string, branch: string): Promise<void>
```

Refuses a `branch` that does not exist in `repo` or holds no committed `factory.yaml`.

**`TASK_ID_VALUE`** · `packages/agent-factory/src/task/launch.ts:36` · constant · ×4 files · ×5 uses

```ts
export const TASK_ID_VALUE
```

The agent value naming a task's id in its Pi's assignment and its thread's record: hooks and tools find their task by `readTask(value)`.

**`requireConventionalTitle`** · `packages/agent-factory/src/task/commitmsg.ts:40-42` · function · ×4 files · ×4 uses

```ts
export function requireConventionalTitle(what: string, title: string): void
```

Refuses a wave or task title that is no conventional commit subject; `what` names it in the refusal.

**`saveDeadTaskWork`** · `packages/agent-factory/src/task/merge.ts:293-306` · function · ×4 files · ×4 uses

```ts
export async function saveDeadTaskWork(slot: PiSlot, deadHolder: SlotOwner): Promise<void>
```

Saves a dead task holder's work before the pool resets or removes its folder: committed on its branch (contract
task-branch), or kept under a ref (`keepUnsavedWork`) when there is a reason not to commit. Throws, so the folder is
kept, when the commit or the keeping fails.

**`taskMarkdown`** · `packages/agent-factory/src/task/task-shape.ts:106-116` · function · ×4 files · ×7 uses

```ts
export function taskMarkdown(task: TaskBody & { files?: readonly string[] }): string
```

The task's text as markdown: what its coder, its reviewer and every view read.

**`writeTask`** · `packages/agent-factory/src/task/tasks.ts:128-130` · function · ×4 files · ×8 uses

```ts
export async function writeTask(record: TaskRecord): Promise<void>
```

**`GateStep`** · `packages/agent-factory/src/task/gates.ts:33-45` · interface · ×3 files · ×8 uses

```ts
export interface GateStep
```

**`MergeResult`** · `packages/agent-factory/src/task/merge.ts:211-218` · type · ×3 files · ×3 uses

```ts
export type MergeResult
```

How a merge ended. `merged`: the main branch is at the task's commit (`merge.ok`). `failed`: nothing was merged, the
`factory-merge` data says why. `conflict`: bringing the main branch in (`integrateTarget`) conflicted on `files` and was aborted.
`gate_failed`: a merge gate failed on the rebased branch. `stale_notes`: files of the rebased change whose note is
stale (`staleNotes`), never for an `asIs` branch. `dirty`: an `asIs` worktree held more than HEAD's
tree before its merge, or its tracked files differ from HEAD after its merge gates, which then passed on a tree the
target would not get. Nothing was merged after any of these. A `failed` move that collided with the target checkout's
uncommitted changes names their files (`checkoutCollides`); that checkout is as it was. One whose target moved on each
attempt is marked `movedEveryAttempt`. `conflict_markers`: the
change's added lines hold a merge's conflict markers in `files`.

**`OUTPUT_LIMIT_REASON`** · `packages/agent-factory/src/task/output-limits.ts:18` · constant · ×3 files · ×3 uses

```ts
export const OUTPUT_LIMIT_REASON
```

The reason a task rests `blocked` with after its stop.

**`REVIEW_BROWSER_SESSION_VALUE`** · `packages/agent-factory/src/task/review-browser.ts:23` · constant · ×3 files · ×3 uses

```ts
export const REVIEW_BROWSER_SESSION_VALUE
```

**`REVIEW_PREVIEW_URL_VALUE`** · `packages/agent-factory/src/task/review-browser.ts:22` · constant · ×3 files · ×3 uses

```ts
export const REVIEW_PREVIEW_URL_VALUE
```

**`REVIEW_SCREENSHOTS_VALUE`** · `packages/agent-factory/src/task/review-browser.ts:24` · constant · ×3 files · ×3 uses

```ts
export const REVIEW_SCREENSHOTS_VALUE
```

**`Spent`** · `packages/agent-factory/src/task/state.ts:122` · type · ×3 files · ×4 uses

```ts
export type Spent<K extends string>
```

Wall time by key of the closed spans (ms); `since`: when the open span began. Computed while folding, never stored.
A task's gate time moves from the state it ran in to `gates`.

**`TASK_SESSION_ENV`** · `packages/agent-factory/src/task/session-inbox.ts:14` · constant · ×3 files · ×3 uses

```ts
export const TASK_SESSION_ENV
```

Set to `1` in the environment of the Pi a runner starts: that Pi holds a task's session (`tool.ts` reads it).

**`TaskLook`** · `packages/agent-factory/src/task/task-views.ts:334` · type · ×3 files · ×10 uses

```ts
export type TaskLook
```

What `taskLook` answers.

**`deleteTask`** · `packages/agent-factory/src/task/launch.ts:453-460` · function · ×3 files · ×3 uses

```ts
export async function deleteTask(record: TaskRecord): Promise<void>
```

Removes the task's own branch (through git), its record,
its runner log, its lock and its inbox. The session file stays.

**`git`** · `packages/agent-factory/src/task/core-test-kit.ts:592-594` · function · ×3 files · ×26 uses

```ts
export function git(cwd: string, ...args: string[]): string
```

**`liveRunners`** · `packages/agent-factory/src/task/launch.ts:417-420` · function · ×3 files · ×3 uses

```ts
export async function liveRunners(record: Pick<TaskRecord, "id" | "sessionId">): Promise<number[]>
```

The task's live runner: the holder of its lock (`lockRunner`), named by the task's session id; as a list.

**`messageText`** · `packages/agent-factory/src/task/state.ts:331-335` · function · ×3 files · ×3 uses

```ts
export function messageText(message: { content?: unknown }): string
```

The text parts of a message's content (a string, or parts of which only `text` ones count), joined by newlines.

**`refusal`** · `packages/agent-factory/src/task/task-views.ts:417-446` · function · ×3 files · ×3 uses

```ts
export function refusal(view: Omit<TaskView, "actions">, action: TaskActionName, wave: TaskWave): FactoryError | null
```

Why the task refuses `action`, null when it takes it: the one check of each task action, which its handler throws and
`TaskView.actions` lists. `wave`: what it reads of its wave. A task of a wave that no longer starts tasks takes
no more work but the answer to its question (invariant 2): from its review on, the gates and the reviewer have seen the
wave's central branch, and a commit of the task would reach it unseen (or, once merged, be lost). A done task its wave still
counts on (neither merged, cancelled nor removed) is not removed: removed, it would count as cancelled and strand the
tasks waiting for it; `waves.remove` removes it with its wave (`wave` null).

**`runGates`** · `packages/agent-factory/src/task/gates.ts:213-223` · function · ×3 files · ×3 uses

```ts
export async function runGates(list: readonly string[][], tree: GateTree): Promise<GateRun>
```

Runs the gates of `list` on `tree` up to the first failing one; a run with a step leaves its gate fact.

**`selectionText`** · `packages/agent-factory/src/task/gates.ts:72-74` · function · ×3 files · ×3 uses

```ts
export function selectionText(selection: TestSelection): string
```

A selection for reading: `12/103` or `all: <reason>`.

**`sessionSummary`** · `packages/agent-factory/src/task/task-views.ts:243-245` · function · ×3 files · ×3 uses

```ts
export async function sessionSummary(session: AgentSession): Promise<SessionSummary>
```

The summary of the session (none: empty), from `cachedSummary`.

**`stopRunners`** · `packages/agent-factory/src/task/launch.ts:423-425` · function · ×3 files · ×3 uses

```ts
export function stopRunners(record: Pick<TaskRecord, "id" | "sessionId">): Promise<void>
```

Ends the task's runners (SIGTERM: the runner aborts its run and frees its pi-slot).

**`tagInGroup`** · `packages/agent-factory/src/task/tasks.ts:72-74` · function · ×3 files · ×3 uses

```ts
export function tagInGroup(tag: string, group: string): boolean
```

Whether `tag` is `group` or lies under it: `a` holds `a/b`, not `ab`.

**`taskLook`** · `packages/agent-factory/src/task/task-views.ts:341-395` · function · ×3 files · ×6 uses

```ts
export async function taskLook(record: TaskRecord, wave: TaskWave): Promise<TaskLook>
```

The task as clients see it, its coder's own usage (no reviews, no scouts; null: unknown, its session file missing
while no runner starts it), its wall time by state and its scouts.
`wave`: what it reads of its wave (`TaskWave`).

**`CHANGELOG_FORMAT`** · `packages/agent-factory/src/task/commitmsg.ts:53-57` · constant · ×2 files · ×2 uses

```ts
export const CHANGELOG_FORMAT
```

What a changelog entry holds, for every writer of one: the coder, the committer, the wave's orchestrator and a workspace's agent.

**`CONFLICT_TASKS`** · `packages/agent-factory/src/task/state.ts:387` · constant · ×2 files · ×2 uses

```ts
export const CONFLICT_TASKS
```

How many conflict rounds in a row a task gets, and conflict tasks (`conflict-<n>`) a wave; the next conflict blocks it.

**`CommitMessage`** · `packages/agent-factory/src/task/commitmsg.ts:27-33` · interface · ×2 files · ×4 uses

```ts
export interface CommitMessage
```

**`FailedGateRun`** · `packages/agent-factory/src/task/merge.ts:198` · type · ×2 files · ×2 uses

```ts
export type FailedGateRun
```

The gate run of a failed merge gate: its `failing` step is set.

**`GateData`** · `packages/agent-factory/src/task/state.ts:74` · type · ×2 files · ×2 uses

```ts
export type GateData
```

A gate step of a round (`gates`), a merge (`merge_gates`) or an `after_merge` hook, as the session stores it.

**`INFRA_EXIT`** · `packages/agent-factory/src/task/state.ts:393` · constant · ×2 files · ×2 uses

```ts
export const INFRA_EXIT
```

Exit code of a hook or gate whose environment is broken (missing packages, tools, services): not the coder's to fix.

**`MergeIntentData`** · `packages/agent-factory/src/task/state.ts:99-102` · interface · ×2 files · ×4 uses

```ts
export interface MergeIntentData
```

Written right before the step of a merge that cannot be undone, so a session that dies during it can tell on resume
whether the merge landed: `commit` is the commit the main branch moves to, `before` where it was.

**`REVIEW_DIFF_ENV`** · `packages/agent-factory/src/task/reviewer.ts:25` · constant · ×2 files · ×2 uses

```ts
export const REVIEW_DIFF_ENV
```

**`ReviewerRun`** · `packages/agent-factory/src/task/reviewer.ts:198-214` · interface · ×2 files · ×3 uses

```ts
export interface ReviewerRun
```

**`STUB_PREFIX`** · `packages/agent-factory/src/task/reviewer.ts:29` · constant · ×2 files · ×2 uses

```ts
export const STUB_PREFIX
```

How an earlier review's tool result reaches the reviewer's model (`pi/reviewer-tool.ts`).

**`SessionSummary`** · `packages/agent-factory/src/task/task-views.ts:138-159` · interface · ×2 files · ×3 uses

```ts
export interface SessionSummary
```

What a task's session file says (`sessionSummary`): a function of its content only. `usage` unrounded.

**`SquashLanding`** · `packages/agent-factory/src/task/merge.ts:190-195` · interface · ×2 files · ×2 uses

```ts
export interface SquashLanding
```

**`StructuredBody`** · `packages/agent-factory/src/task/task-shape.ts:23-27` · type · ×2 files · ×2 uses

```ts
export type StructuredBody
```

A task as fields, as stored: every list present.

**`TASK_BODY_PROPERTIES`** · `packages/agent-factory/src/task/task-shape.ts:121-140` · constant · ×2 files · ×2 uses

```ts
export const TASK_BODY_PROPERTIES
```

pi-schema properties of a task's body, shared by every action and tool that writes a task.

**`TASK_ENTRY`** · `packages/agent-factory/src/task/core-test-kit.ts:751` · constant · ×2 files · ×3 uses

```ts
export const TASK_ENTRY
```

**`TASK_WAVE_ENV`** · `packages/agent-factory/src/task/launch.ts:34` · constant · ×2 files · ×2 uses

```ts
export const TASK_WAVE_ENV
```

The env var naming a wave task's wave to its runner, which pokes that wave when it ends with the task at rest.

**`Task`** · `packages/agent-factory/src/task/state.ts:57-66` · interface · ×2 files · ×2 uses

```ts
export interface Task extends StartPayload
```

**`TaskActionName`** · `packages/agent-factory/src/task/task-views.ts:119` · type · ×2 files · ×1 uses

```ts
export type TaskActionName
```

**`TaskWave`** · `packages/agent-factory/src/task/task-views.ts:135` · type · ×2 files · ×4 uses

```ts
export type TaskWave
```

What a task's view reads of its wave, read by its caller (the wave tier's `taskWave`): null outside one, `removed`
when its wave is gone. `isFinal`: the stage is one the wave rests in for good. `startsTasks`: the wave starts and runs
tasks at its stage.

**`TimelineEntry`** · `packages/agent-factory/src/task/task-views.ts:124-128` · interface · ×2 files · ×3 uses

```ts
export interface TimelineEntry
```

`coder`/`user` data is `{text}`; the others carry the `factory-*` entry's data unchanged.

**`agreedCommitMessage`** · `packages/agent-factory/src/task/commitmsg.ts:114-125` · function · ×2 files · ×2 uses

```ts
export function agreedCommitMessage(text: string): CommitMessage
```

The message a user agreed to: a title of any form, then optionally a blank line and a body of any form. Trailing
whitespace is dropped, the rest stays as given. Refused as `invalid` when a commit could not carry it as it is.

**`approvedFrom`** · `packages/agent-factory/src/task/state.ts:402-404` · function · ×2 files · ×2 uses

```ts
export function approvedFrom(status: ReviewStatus, findings: Finding[]): boolean
```

`approved` is never the reviewer's own claim: it follows from the severities. Only a blocker or major finding rejects.

**`checkTaskBody`** · `packages/agent-factory/src/task/task-shape.ts:77-94` · function · ×2 files · ×2 uses

```ts
export function checkTaskBody(raw: Record<string, unknown>, where: string): TaskBody
```

The body of `raw` checked and normalised; `where` starts every error (e.g. "tasks[0]").

**`decideAsk`** · `packages/agent-factory/src/task/tool-outbox.ts:52-61` · function · ×2 files · ×2 uses

```ts
export function decideAsk(params: AskParams, snapshot: Snapshot | undefined): AskOutcome
```

Checks a coder's ask against its task's state: only a running task's coder asks, a structured ask must be valid.

**`decideNote`** · `packages/agent-factory/src/task/tool-outbox.ts:35-49` · function · ×2 files · ×2 uses

```ts
export function decideNote({ kind, text, task: receiver, point }: NoteData, snapshot: Snapshot | undefined, task: Pick<TaskRecord, "id" | "wave"> | undefined): NoteOutcome
```

Checks a coder's note against its task's state (`snapshot`) and record (`task`, used by a handover only).

**`droppedWork`** · `packages/agent-factory/src/task/task-steps.ts:47-56` · function · ×2 files · ×3 uses

```ts
export async function droppedWork(record: TaskRecord, force: boolean, landed = false): Promise<string | null>
```

What removing the task would drop; refused (detail `force`) without `force` when that is anything. `landed`: its
commits are merged whatever its branch holds (a done task of a merged wave: squashed or rebased, they are copies there).

**`failingTests`** · `packages/agent-factory/src/task/gates.ts:145-156` · function · ×2 files · ×2 uses

```ts
export function failingTests(output: string): string[]
```

The failing test names in a run's output, at most `MAX_NAMES`, in order and without repeats.

**`gateStepPassed`** · `packages/agent-factory/src/task/gates.ts:252-254` · function · ×2 files · ×4 uses

```ts
export function gateStepPassed(step: GateStep): boolean
```

Whether a gate step passed: exit 0, not killed.

**`isResting`** · `packages/agent-factory/src/task/state.ts:28` · constant · ×2 files · ×2 uses

```ts
export const isResting
```

**`lastFactoryState`** · `packages/agent-factory/src/task/session-inbox.ts:28-30` · function · ×2 files · ×2 uses

```ts
export async function lastFactoryState(sessionDir: string, sessionId: string): Promise<StateData | undefined>
```

The data of the last `factory-state` entry of the session file, `undefined` before the first.

**`launchTask`** · `packages/agent-factory/src/task/launch.ts:181-256` · function · ×2 files · ×2 uses

```ts
export async function launchTask(input: LaunchInput): Promise<TaskRecord>
```

**`lockTask`** · `packages/agent-factory/src/task/tasks.ts:219-221` · function · ×2 files · ×2 uses

```ts
export async function lockTask(id: string): Promise<void>
```

Takes the task's lock for this process. Throws a `busy` FactoryError of one sentence while a live process holds it.

**`minorFindings`** · `packages/agent-factory/src/task/state.ts:76-78` · function · ×2 files · ×2 uses

```ts
export function minorFindings(round: number, findings: readonly Finding[]): MinorFinding[]
```

**`moveBranch`** · `packages/agent-factory/src/task/merge.ts:883-887` · function · ×2 files · ×2 uses

```ts
export async function moveBranch(move: BranchMove): Promise<CommandResult>
```

Moves `branch` to `commit` under the merge lock (`MOVE_TARGET_SCRIPT`); exit `TARGET_MOVED_EXIT` when the branch
moved meanwhile, `CHECKOUT_RESET_EXIT` when its checkout's uncommitted changes conflict with it, nothing moved. The
update is not killed by a cancel: a fast-forward cut in half leaves the branch's checkout partly updated.

**`needsAttention`** · `packages/agent-factory/src/task/task-views.ts:457-459` · function · ×2 files · ×2 uses

```ts
export function needsAttention(view: TaskView): boolean
```

It rests and waits for someone: every resting state but `done`.

**`passed`** · `packages/agent-factory/src/task/state.ts:397-399` · function · ×2 files · ×2 uses

```ts
export function passed(result: CommandResult): boolean
```

**`rebuild`** · `packages/agent-factory/src/task/state.ts:315-323` · function · ×2 files · ×3 uses

```ts
export function rebuild(entries: Iterable<{ type?: unknown }>): Snapshot | undefined
```

The task of a session branch, or undefined when the branch holds no `factory-task` entry. Unknown `factory-*` entries are skipped.

**`removeHome`** · `packages/agent-factory/src/task/core-test-kit.ts:559-584` · function · ×2 files · ×2 uses

```ts
export function removeHome(home: string): void
```

Stops every process whose command line holds `home` (a unique temporary directory), then removes it.

**`runReviewer`** · `packages/agent-factory/src/task/reviewer.ts:227-260` · function · ×2 files · ×2 uses

```ts
export async function runReviewer(input: ReviewerLaunch): Promise<ReviewerRun>
```

One run of a reviewer child: the diff behind `read_diff`, the verdict read from its events.

**`scoutLastFacts`** · `packages/agent-factory/src/task/task-views.ts:309-311` · function · ×2 files · ×2 uses

```ts
export function scoutLastFacts(scouts: readonly ScoutRead[]): [string, string][]
```

The end of each scout that ended, by agent handle.

**`stackCommit`** · `packages/agent-factory/src/task/launch.ts:125-134` · function · ×2 files · ×2 uses

```ts
export async function stackCommit(exec: Exec, repo: string, branch: string, changes: readonly { base: string; tree: string }[]): Promise<string | null>
```

One commit on the tip of `branch` holding every passed change (`base` commit -> `tree`) merged in, in order, each
by a three-way merge from its `base`; null at the first conflict. Touches no worktree and no ref.

**`stopPiSlotHosts`** · `packages/agent-factory/src/task/core-test-kit.ts:510-519` · function · ×2 files · ×2 uses

```ts
export async function stopPiSlotHosts(): Promise<void>
```

Stops the host of every pi-slot and reading folder of the test's home: a host keeps the environment of the case that started it.

**`summarize`** · `packages/agent-factory/src/task/task-views.ts:190-230` · function · ×2 files · ×2 uses

```ts
export function summarize(entries: Record<string, unknown>[]): SessionSummary
```

The plugin's reducer (`rebuild`), and what no custom entry holds: usage, the coder's last message and the handoff of
its report, the last message holding a `Handoff` label (neither counts its answer to the commit message ask).

**`taskLastFacts`** · `packages/agent-factory/src/task/task-views.ts:314-317` · function · ×2 files · ×2 uses

```ts
export function taskLastFacts({ view, scouts }: TaskLook): Map<string, string>
```

The last fact its records hold of each run of the task, by agent handle: its coder's last state entry, its scouts' ends.

**`taskLockPath`** · `packages/agent-factory/src/task/tasks.ts:107-109` · function · ×2 files · ×2 uses

```ts
export function taskLockPath(id: string): string
```

**`taskTimeline`** · `packages/agent-factory/src/task/task-views.ts:543-550` · function · ×2 files · ×2 uses

```ts
export async function taskTimeline(record: TaskRecord, since: number): Promise<{ entries: TimelineEntry[]; next: number }>
```

The task's entries after the cursor `since` (0: from the start), oldest first; `next` is the cursor behind them.

**`tasksDir`** · `packages/agent-factory/src/task/tasks.ts:86-88` · function · ×2 files · ×3 uses

```ts
export function tasksDir(): string
```

**`tasksIn`** · `packages/agent-factory/src/task/task-views.ts:573-576` · function · ×2 files · ×2 uses

```ts
export async function tasksIn(repo: string | undefined, tag: string | undefined): Promise<TaskRecord[]>
```

The tasks of `repo` (every repository's without), only those in the tag group `tag` when given.

**`testFiles`** · `packages/agent-factory/src/task/task-shape.ts:34-39` · function · ×2 files · ×2 uses

```ts
export function testFiles(task: TaskBody, kinds: readonly TestKind[] = FILE_TEST_KINDS): string[]
```

The repository paths of the test files `task` names under `kinds`, each once; none for a text task or a `ui` test.

**`until`** · `packages/agent-factory/src/task/core-test-kit.ts:643-649` · function · ×2 files · ×2 uses

```ts
export async function until(check: () => boolean | Promise<boolean>, timeoutMs = 30_000): Promise<void>
```

**`verdictEnding`** · `packages/agent-factory/src/task/reviewer.ts:194-196` · function · ×2 files · ×3 uses

```ts
export function verdictEnding(isThread: boolean): string
```

How the reviewer finishes: on an engine thread with its handoff, on Pi with the verdict tool.

**`BROWSER_COMMANDS`** · `packages/agent-factory/src/task/review-browser.ts:57` · constant · ×1 files · ×2 uses

```ts
export const BROWSER_COMMANDS
```

**`CHECKOUT_RESET_EXIT`** · `packages/agent-factory/src/task/merge.ts:115` · constant · ×1 files · ×1 uses

```ts
export const CHECKOUT_RESET_EXIT
```

Exit code of `move-target.sh` when the checkout's uncommitted changes did not apply back: it was reset, nothing moved.

**`COMMIT_BODY_MAX_CHARS`** · `packages/agent-factory/src/task/commitmsg.ts:22` · constant · ×1 files · ×1 uses

```ts
export const COMMIT_BODY_MAX_CHARS
```

The longest commit body taken from any of them: it goes to `git commit -m` as one argument.

**`COMMIT_BODY_MAX_LINES`** · `packages/agent-factory/src/task/commitmsg.ts:23` · constant · ×1 files · ×1 uses

```ts
export const COMMIT_BODY_MAX_LINES
```

**`COMMIT_MESSAGE_FORMAT`** · `packages/agent-factory/src/task/commitmsg.ts:60-64` · constant · ×1 files · ×1 uses

```ts
export const COMMIT_MESSAGE_FORMAT
```

The message format `parseCommitMessage` reads, as a model is asked for it: the coder and the committer role.

**`COMMIT_TITLE_MAX_CHARS`** · `packages/agent-factory/src/task/commitmsg.ts:20` · constant · ×1 files · ×1 uses

```ts
export const COMMIT_TITLE_MAX_CHARS
```

The longest commit title taken from a coder, the committer or an agreed message.

**`ChangelogEntry`** · `packages/agent-factory/src/task/merge.ts:188` · type · ×1 files · ×1 uses

```ts
export type ChangelogEntry
```

A changelog entry of a landing; `commit`: the one it names (a plan's wave), absent: the landing commit.

**`CommitAsk`** · `packages/agent-factory/src/task/ops.ts:111` · type · ×1 files · ×1 uses

```ts
export type CommitAsk
```

The commit message ask of a passed round awaiting the coder's answer: the state it passed into, the tree that passed.

**`ContractRef`** · `packages/agent-factory/src/task/task-shape.ts:19` · type · ×1 files · ×2 uses

```ts
export type ContractRef
```

What the task builds against: a contract of the plan, or one fact of it.

**`ContractStamp`** · `packages/agent-factory/src/task/tasks.ts:58` · type · ×1 files · ×4 uses

```ts
export type ContractStamp
```

A contract as a task saw it: the hash of the whole and of each fact (by its path in the store).

**`DONE_REFUSAL`** · `packages/agent-factory/src/task/launch.ts:336` · constant · ×1 files · ×1 uses

```ts
export const DONE_REFUSAL
```

A done task of a wave takes no message: more work for the wave is `waves.add`; a cancelled one keeps what it did.

**`EntryData`** · `packages/agent-factory/src/task/state.ts:203-219` · interface · ×1 files · ×1 uses

```ts
export interface EntryData
```

The data of each `custom` entry the extension writes, by its `customType`.

**`EntryType`** · `packages/agent-factory/src/task/state.ts:221` · type · ×1 files · ×1 uses

```ts
export type EntryType
```

**`GIT_ENV`** · `packages/agent-factory/src/task/core-test-kit.ts:420-427` · constant · ×1 files · ×3 uses

```ts
export const GIT_ENV
```

The git identity and config every fixture runs git with.

**`GateRecord`** · `packages/agent-factory/src/task/gates.ts:87` · type · ×1 files · ×1 uses

```ts
export type GateRecord
```

Whose gate run it is, as its gate fact names it (contract run-facts). With `merges` (a batch) `kind` stays that of
the merge running it, which decides the cores it books; the fact says `merge_batch`.

**`IndexedTask`** · `packages/agent-factory/src/task/tasks.ts:61` · type · ×1 files · ×7 uses

```ts
export type IndexedTask
```

A line of the task index: the fields of a record that never change after its first write.

**`KILLED_EXIT`** · `packages/agent-factory/src/task/state.ts:395` · constant · ×1 files · ×1 uses

```ts
export const KILLED_EXIT
```

The exit a gate fact holds for a step a signal ended.

**`LandHookEnd`** · `packages/agent-factory/src/task/land-hook.ts:58-65` · interface · ×1 files · ×2 uses

```ts
export interface LandHookEnd extends LandHook
```

**`LaunchInput`** · `packages/agent-factory/src/task/launch.ts:136-179` · interface · ×1 files · ×1 uses

```ts
export interface LaunchInput
```

**`MERGE_ATTEMPTS`** · `packages/agent-factory/src/task/merge.ts:117` · constant · ×1 files · ×1 uses

```ts
export const MERGE_ATTEMPTS
```

How often a merge brings the main branch in and runs its gates, again when that or the merged branch moved meanwhile.

**`MergeInput`** · `packages/agent-factory/src/task/merge.ts:133-185` · interface · ×1 files · ×2 uses

```ts
export interface MergeInput
```

**`MergeOutcome`** · `packages/agent-factory/src/task/merge.ts:220-223` · interface · ×1 files · ×1 uses

```ts
export interface MergeOutcome
```

**`MergedTask`** · `packages/agent-factory/src/task/merge.ts:94` · type · ×1 files · ×1 uses

```ts
export type MergedTask
```

A task as `mergeTask` takes it, also a wave or a plan landing: its agents play no part in a merge.

**`MessageRoute`** · `packages/agent-factory/src/task/ops.ts:207-213` · type · ×1 files · ×2 uses

```ts
export type MessageRoute
```

What a message to the task does, by its state; the host applies it in its own way:
- `merging`, `done`: refused (a done task of a wave, `refusesDone`)
- `answer`: the answer to the open question, `resumeAnswered` continues its round
- `into_round`: the task is not resting, the message goes into its running round
- `opens`: a resting task, `startRun` opens a run with `opening`
- `blocked`: the opening failed, the task already ended `blocked` with `reason`

**`OUTPUT_STOP_REFUSAL`** · `packages/agent-factory/src/task/output-limits.ts:20` · constant · ×1 files · ×1 uses

```ts
export const OUTPUT_STOP_REFUSAL
```

Why a tool call after the stop is refused.

**`OpResult`** · `packages/agent-factory/src/task/ops.ts:60` · type · ×1 files · ×2 uses

```ts
export type OpResult
```

**`OpsDeps`** · `packages/agent-factory/src/task/ops.ts:81-108` · interface · ×1 files · ×2 uses

```ts
export interface OpsDeps
```

The session state and the Pi capabilities the operations use.

**`PushOutcome`** · `packages/agent-factory/src/task/land-hook.ts:51-56` · interface · ×1 files · ×1 uses

```ts
export interface PushOutcome
```

What a push of a landing or of a plan's central branch did.

**`REVIEW_WORKSPACE_ENV`** · `packages/agent-factory/src/task/reviewer.ts:27` · constant · ×1 files · ×2 uses

```ts
export const REVIEW_WORKSPACE_ENV
```

The workspace a workspace's reviewer works for: the owner of the folders it borrows.

**`RUNNER_START_WAIT_MS`** · `packages/agent-factory/src/task/launch.ts:43` · constant · ×1 files · ×1 uses

```ts
export const RUNNER_START_WAIT_MS
```

How long a start, or a cancel or retry of an interrupted task, waits for its runner to write a state or end; a wave's start for its runner to look at it.

**`ReviewData`** · `packages/agent-factory/src/task/state.ts:80-93` · interface · ×1 files · ×1 uses

```ts
export interface ReviewData
```

**`ReviewStatus`** · `packages/agent-factory/src/task/state.ts:33` · type · ×1 files · ×1 uses

```ts
export type ReviewStatus
```

**`SNAPSHOT_VERSION`** · `packages/agent-factory/src/task/state.ts:135` · constant · ×1 files · ×1 uses

```ts
export const SNAPSHOT_VERSION
```

The shape of `Snapshot` in a cached session summary (`cache/sessions`): a cache of another version is read again. Raise it with every change of Snapshot or of the summary.

**`STATUS_KEY`** · `packages/agent-factory/src/task/ops.ts:56` · constant · ×1 files · ×1 uses

```ts
export const STATUS_KEY
```

Shows what the pipeline does: set while a round, a review or a merge runs.

**`SYNC_MESSAGE_TYPE`** · `packages/agent-factory/src/task/worktree-sync.ts:23` · constant · ×1 files · ×1 uses

```ts
export const SYNC_MESSAGE_TYPE
```

Custom type of the message that tells the coder of a sync of its worktree.

**`ScoutRead`** · `packages/agent-factory/src/task/task-views.ts:289` · type · ×1 files · ×4 uses

```ts
export type ScoutRead
```

A scout's view, its own usage (contract runs: null once it began running without a session file), the tokens its session holds now and its first turn's usage.

**`SessionEntry`** · `packages/agent-factory/src/task/output-limits.ts:26` · type · ×1 files · ×1 uses

```ts
export type SessionEntry
```

**`Snapshot`** · `packages/agent-factory/src/task/state.ts:138-192` · interface · ×1 files · ×1 uses

```ts
export interface Snapshot
```

What the extension knows about its task: rebuilt from the session's entries, updated with every entry it writes.

**`StateData`** · `packages/agent-factory/src/task/state.ts:112-116` · interface · ×1 files · ×1 uses

```ts
export interface StateData
```

**`TARGET_MOVED_EXIT`** · `packages/agent-factory/src/task/merge.ts:113` · constant · ×1 files · ×1 uses

```ts
export const TARGET_MOVED_EXIT
```

Exit code of `move-target.sh` when the branch moved past the base of the commit it was to move to: read again and retry.

**`TaskAgents`** · `packages/agent-factory/src/task/state.ts:36-38` · interface · ×1 files · ×1 uses

```ts
export interface TaskAgents
```

A task's launches, written once by `launchTask`: they do not change between rounds.

**`TaskBody`** · `packages/agent-factory/src/task/task-shape.ts:28` · type · ×1 files · ×2 uses

```ts
export type TaskBody
```

**`TestSelection`** · `packages/agent-factory/src/task/gates.ts:48` · type · ×1 files · ×1 uses

```ts
export type TestSelection
```

What a step said it ran: `selected` of `total` test files, or every test for `all`, the reason.

**`TextBody`** · `packages/agent-factory/src/task/task-shape.ts:21` · type · ×1 files · ×1 uses

```ts
export type TextBody
```

A task as one text: the supervisor's, the reviewer's fix, the factory's own (conflict, minors).

**`TimelineKind`** · `packages/agent-factory/src/task/task-views.ts:121` · type · ×1 files · ×0 uses

```ts
export type TimelineKind
```

**`appendOutbox`** · `packages/agent-factory/src/task/tool-outbox.ts:72-75` · function · ×1 files · ×2 uses

```ts
export async function appendOutbox(session: AgentSession, line: OutboxLine): Promise<void>
```

**`applyEntry`** · `packages/agent-factory/src/task/state.ts:309-312` · function · ×1 files · ×2 uses

```ts
export function applyEntry<K extends EntryType>(snapshot: Snapshot | undefined, customType: K, data: EntryData[K], at = new Date().toISOString()): Snapshot | undefined
```

**`askSupervisor`** · `packages/agent-factory/src/task/ops.ts:151-154` · function · ×1 files · ×1 uses

```ts
export function askSupervisor(deps: OpsDeps, current: Snapshot, text: string, ask?: DecisionAsk): void
```

The coder's question to the supervisor (`factory_ask_supervisor`): the task rests in `waiting_answer` until the next message.

**`askTurnRefusal`** · `packages/agent-factory/src/task/tool-outbox.ts:64-68` · function · ×1 files · ×1 uses

```ts
export function askTurnRefusal(callCount: number, hasPendingMessages: boolean): string | null
```

Why an ask that is otherwise fine could not end the turn; null when it can. `callCount`: the calls of its message.

**`blockingGates`** · `packages/agent-factory/src/task/gates.ts:226-229` · function · ×1 files · ×1 uses

```ts
export function blockingGates(config: FactoryConfig): string[][]
```

The gates of a lone task's merge: `task_gates` alone where the repository keeps `gates` out of it and has any.

**`boundaryDrafts`** · `packages/agent-factory/src/task/output-limits.ts:91-98` · function · ×1 files · ×1 uses

```ts
export async function boundaryDrafts<SyncDraft>(entries: readonly SessionEntry[], settings: Settings, goesOn: boolean, sync: () => Promise<SyncDraft | undefined>)
```

The messages due at a step boundary of a running agent. `goesOn`: another model request follows anyway. A report is
asked only of an agent that goes on; the stop always gets its one handoff turn.

**`boundarySync`** · `packages/agent-factory/src/task/worktree-sync.ts:32-39` · function · ×1 files · ×1 uses

```ts
export async function boundarySync(exec: Exec, cwd: string, task: Pick<Task, "branch" | "mainBranch" | "baseSha">, record: Pick<TaskRecord, "wave" | "repo" | "origin"> | undefined, syncRecords: SyncRecords): Promise<string | null>
```

Merges the mainBranch's tip into the worktree `cwd` of a running coder's `task`; the text the coder must read of it,
null when none. A failure is logged and leaves the coder's turn as it is.

**`cachedSummary`** · `packages/agent-factory/src/task/task-views.ts:255-286` · function · ×1 files · ×1 uses

```ts
export async function cachedSummary<Summary extends SessionSummary>(session: AgentSession, cacheSuffix: string, summarizeEntries: (entries: Record<string, unknown>[]) => Summary): Promise<Summary>
```

What `summarizeEntries` makes of the session's entries (none: of an empty list), run again only when its file's size or
mtime changed. That of a finished task (`done`, `cancelled`) or of a file at rest is kept on disk too, so a new
process does not parse every session ever run: `cache/sessions/<file name><cacheSuffix>`, one suffix per
`summarizeEntries`. Its result must survive JSON; a changed shape raises `SNAPSHOT_VERSION`.

**`callsTool`** · `packages/agent-factory/src/task/output-limits.ts:41-44` · function · ×1 files · ×1 uses

```ts
export function callsTool(entry: SessionEntry, tools: readonly string[]): boolean
```

Whether the entry is an assistant message calling one of `tools`.

**`caseDigits`** · `packages/agent-factory/src/task/core-test-kit.ts:403` · constant · ×1 files · ×2 uses

```ts
export const caseDigits
```

`n` as the last group of an id: 12 digits.

**`caseSerial`** · `packages/agent-factory/src/task/core-test-kit.ts:400` · constant · ×1 files · ×5 uses

```ts
export const caseSerial
```

The running test's serial, 1 and up; 0 outside a `caseTests` body.

**`caseTests`** · `packages/agent-factory/src/task/core-test-kit.ts:406-417` · function · ×1 files · ×2 uses

```ts
export function caseTests(setup?: () => void | Promise<void>): (name: string, body: () => unknown, timeoutMs?: number) => void
```

A `test` whose body (after `setup`, when given) runs in a scope of its own.

**`changelogText`** · `packages/agent-factory/src/task/commitmsg.ts:89-91` · function · ×1 files · ×1 uses

```ts
export function changelogText(message: CommitMessage): string
```

The changelog entry of a change committed with `message`: the one written for it, else its body.

**`closeSpan`** · `packages/agent-factory/src/task/state.ts:125-127` · function · ×1 files · ×4 uses

```ts
export function closeSpan<K extends string>(spent: Spent<K>, key: K, at: string): Spent<K>
```

Closes the open span at `at` and counts it for `key`.

**`commitMessageFallback`** · `packages/agent-factory/src/task/commitmsg.ts:45-47` · function · ×1 files · ×2 uses

```ts
export function commitMessageFallback(taskTitle: string): CommitMessage
```

The message of a task whose title is used as it is: a conventional title, or the fallback of an invalid answer.

**`commitText`** · `packages/agent-factory/src/task/commitmsg.ts:128-130` · function · ×1 files · ×1 uses

```ts
export function commitText(message: CommitMessage): string
```

The message as `git commit -m` takes it.

**`conflictMessage`** · `packages/agent-factory/src/task/ops.ts:124-126` · function · ×1 files · ×1 uses

```ts
export function conflictMessage(round: number, content: string): CoderMessage
```

The feedback message of a `conflict` round that opens a run.

**`copyRepoTemplate`** · `packages/agent-factory/src/task/core-test-kit.ts:604-618` · function · ×1 files · ×1 uses

```ts
export function copyRepoTemplate(repo: string, key: string, build: (template: string) => void): void
```

Makes `repo` as `build` does, which gets an empty repo with `main` unborn. The process's first call per `key` builds,
so a key names the whole content; each repo is a copy of its own. `build` leaves no linked worktree and no absolute
path behind: the copy lies elsewhere.

**`createWorktree`** · `packages/agent-factory/src/task/launch.ts:89-106` · function · ×1 files · ×1 uses

```ts
export async function createWorktree(exec: Exec, repo: string, name: string, base: string): Promise<string>
```

The new worktree's path. A failure removes what the attempt left (a worktree on `name`, the branch `name`).

**`currentTasks`** · `packages/agent-factory/src/task/task-views.ts:556-560` · function · ×1 files · ×1 uses

```ts
export async function currentTasks(records: readonly TaskRecord[], listedWaveIds: ReadonlySet<string>): Promise<TaskRecord[]>
```

Those of `records` in the default listing: unfinished, of a wave in `listedWaveIds`, or outside waves and ended within `RECENT_TASKS_MS`.

**`endRound`** · `packages/agent-factory/src/task/ops.ts:327-352` · function · ×1 files · ×1 uses

```ts
export async function endRound(deps: OpsDeps, current: Snapshot, run: { stopReason: string | null; answer: string }, asked: CommitAsk | undefined): Promise<{ result: RoundResult; commitAsk?: CommitAsk }>
```

The steps of the round a coder run ended, not aborted: `stopReason` blocks it as it is (an agent error, the output
limit); else the answer `answer` (the run's last text) to the open commit message ask `asked`, unless the coder
changed files with it, else the round's pipeline. Answers its entries and, for a passed round, its commit message ask.

**`fakeRecord`** · `packages/agent-factory/src/task/core-test-kit.ts:730-745` · function · ×1 files · ×1 uses

```ts
export function fakeRecord(id: string, repo: string): TaskRecord
```

**`finishMerge`** · `packages/agent-factory/src/task/ops.ts:392-412` · function · ×1 files · ×1 uses

```ts
export async function finishMerge(deps: OpsDeps, current: Snapshot): Promise<void>
```

The merge of a task in `merging`, with the entries it ends in. Started without being awaited, from `agent_settled`
after a passed `auto` round and from `applyReviewed`. A rebase that conflicts, or a merge gate that fails on the
rebased branch, sends its feedback, which starts the coder's round unless the run's rounds are used up.

**`followUpMessages`** · `packages/agent-factory/src/task/state.ts:348-368` · function · ×1 files · ×1 uses

```ts
export function followUpMessages(entries: Iterable<{ type: string }>): string[]
```

The user's messages to the task of a session branch after its request, in order: the user `message` entries after
the `factory-task` entry but the first (the request `/factory start` sends), `/factory` commands and the prompts of
`/factory retry`. Feedback is a `custom_message` entry and never one of them. A thread task's log holds no user
`message` entries: its messages are the `factory-message` entries.

**`gatesSection`** · `packages/agent-factory/src/task/reviewer.ts:287-292` · function · ×1 files · ×1 uses

```ts
export function gatesSection(gates: GateData[]): string[]
```

The prompt lines on the gates the reviewed state passed (each step's command, time and output tail, which names a
test step's files): the reviewer reads them instead of running them again.

**`indexedTasks`** · `packages/agent-factory/src/task/tasks.ts:182-190` · function · ×1 files · ×2 uses

```ts
export async function indexedTasks(): Promise<IndexedTask[]>
```

Every task's index line, in no order; reads only the records the index lacks, and adds them to it. An invalid record is left out.

**`innerReruns`** · `packages/agent-factory/src/task/gates.ts:119-133` · function · ×1 files · ×1 uses

```ts
export function innerReruns(output: string): { flaky: string[]; failing: string[]; reran: boolean }
```

What the output's last line, its trailer (`rerunsTrailer`), says the step reran: `flaky` (passed then), `failing`
(failed again), `reran` whether it reran anything.

**`integrateTarget`** · `packages/agent-factory/src/task/merge.ts:346-364` · function · ×1 files · ×1 uses

```ts
export async function integrateTarget(exec: Exec, cleanup: Exec, root: string, task: MergedTask, keepCommits = false): Promise<string[] | null>
```

Brings the target into the branch of `root`; the conflicting files, else null.
- A branch holding the target stays as it is
- One to keep (`keepCommits`) or with merge commits of its own gets the target merged in
- Any other is rebased; from a stack commit only its own commits replay
- A stacked branch with merge commits holds the predecessors' changes as they were when it started, not as they
  landed: its merge takes out what the target does not hold of them, also when the branch holds the target already
  (`withoutStackLeftovers`)

**`isConventionalTitle`** · `packages/agent-factory/src/task/commitmsg.ts:35-37` · function · ×1 files · ×1 uses

```ts
export function isConventionalTitle(title: string): boolean
```

**`isFactoryTurn`** · `packages/agent-factory/src/task/state.ts:29` · constant · ×1 files · ×1 uses

```ts
export const isFactoryTurn
```

**`isOutputStopped`** · `packages/agent-factory/src/task/output-limits.ts:63-65` · function · ×1 files · ×2 uses

```ts
export function isOutputStopped(entries: Iterable<SessionEntry>): boolean
```

Whether the stop was told in the current round: the agent's tool calls are refused and its round ends blocked.

**`isTaskTag`** · `packages/agent-factory/src/task/tasks.ts:67-69` · function · ×1 files · ×1 uses

```ts
export function isTaskTag(tag: string): boolean
```

**`landHooksDir`** · `packages/agent-factory/src/task/land-hook.ts:76` · constant · ×1 files · ×1 uses

```ts
export const landHooksDir
```

**`landHooksOf`** · `packages/agent-factory/src/task/land-hook.ts:208-219` · function · ×1 files · ×1 uses

```ts
export async function landHooksOf(origin: string): Promise<{ ended: LandHookEnd[]; isRunning: boolean }>
```

The hooks `origin` declared, read once: a hook that ends meanwhile cannot be missed by both answers.

**`lastActivity`** · `packages/agent-factory/src/task/task-views.ts:401-407` · function · ×1 files · ×1 uses

```ts
export async function lastActivity(session: AgentSession, threadActivityAt: string | null): Promise<number | null>
```

When the session's agent last did something (epoch ms), null before anything: the last write of a Pi session's file; of
a session with engine threads, whose work is in their transcripts, `threadActivityAt` (its summary's).

**`lastAssistantText`** · `packages/agent-factory/src/task/commit-writer.ts:89-92` · function · ×1 files · ×1 uses

```ts
export function lastAssistantText(events: readonly PiEvent[]): string
```

The last text an assistant message of a run holds, "" for none.

**`mergeTask`** · `packages/agent-factory/src/task/merge.ts:889-896` · function · ×1 files · ×1 uses

```ts
export async function mergeTask(input: MergeInput): Promise<MergeOutcome>
```

**`newTaskSession`** · `packages/agent-factory/src/task/ops.ts:119-121` · function · ×1 files · ×1 uses

```ts
export function newTaskSession(): TaskSession
```

**`noted`** · `packages/agent-factory/src/task/core-test-kit.ts:384-391` · function · ×1 files · ×1 uses

```ts
export function noted<T = unknown>(kind: string): T[]
```

What the fake `pi`s of this test noted of `kind`, oldest first.

**`outputSpan`** · `packages/agent-factory/src/task/output-limits.ts:49-57` · function · ×1 files · ×1 uses

```ts
export function outputSpan(entries: Iterable<SessionEntry>, opensSpan: (entry: SessionEntry) => boolean, toldType: string): OutputSpan
```

The output tokens after the last entry `opensSpan` holds for, and whether a `toldType` message came after it.

**`parseCommitMessage`** · `packages/agent-factory/src/task/commitmsg.ts:99-108` · function · ×1 files · ×1 uses

```ts
export function parseCommitMessage(answer: string): CommitMessage | null
```

The coder's answer as a commit message, or null when it is not one: a title matching `COMMIT_TITLE_RE` of at most
`COMMIT_TITLE_MAX_CHARS` characters, a blank line, and one or more lines each starting with `- `, at most
`COMMIT_BODY_MAX_LINES` lines and `COMMIT_BODY_MAX_CHARS` characters, no control character but the newline. A
surrounding code fence is dropped, the changelog entry below it split off.

**`parseVerdict`** · `packages/agent-factory/src/task/reviewer.ts:154-161` · function · ×1 files · ×1 uses

```ts
export function parseVerdict(value: unknown): Verdict | string
```

A verdict in `submit_verdict`'s parameters (a thread's handoff has the same), or a string that says what is wrong with it.

**`pushLanded`** · `packages/agent-factory/src/task/land-hook.ts:156-192` · function · ×1 files · ×1 uses

```ts
export async function pushLanded(repo: string, branch: string, commit: string, config: FactoryConfig, gates = blockingGates(config)): Promise<LandedPush | null>
```

Pushes `commit`, landed on `branch`, to the branch's upstream; null with `push: false`. When other hosts landed
meanwhile, their commits come in and the merge of both is pushed once `gates` passed on it.

**`pushPlanCentral`** · `packages/agent-factory/src/task/land-hook.ts:198-205` · function · ×1 files · ×1 uses

```ts
export async function pushPlanCentral(repo: string, branch: string, target: string, commit: string, config: FactoryConfig): Promise<PushOutcome>
```

Pushes `commit` as `refs/heads/<branch>` to the remote of `target`'s upstream; its line is the pushed ref
(`<remote>/<branch> at <commit>`) or why it was not pushed.

**`readDiffText`** · `packages/agent-factory/src/task/reviewer.ts:92-103` · function · ×1 files · ×1 uses

```ts
export function readDiffText(json: string, paths?: readonly string[]): string
```

`read_diff`'s text of the diff file `json` (`{paths, patch}`): all of it, or only `paths` when given.

**`readFactoryStates`** · `packages/agent-factory/src/task/session-inbox.ts:17-20` · function · ×1 files · ×2 uses

```ts
export async function readFactoryStates(sessionDir: string, sessionId: string): Promise<{ count: number; last: StateData | undefined }>
```

The `factory-state` entries of the session file so far: how many, and the data of the last one.

**`record`** · `packages/agent-factory/src/task/ops.ts:129-132` · function · ×1 files · ×1 uses

```ts
export function record<K extends EntryType>(deps: OpsDeps, customType: K, data: EntryData[K]): void
```

Appends an entry and keeps the snapshot in step with it.

**`refreshTarget`** · `packages/agent-factory/src/task/upstream.ts:124-129` · function · ×1 files · ×1 uses

```ts
export function refreshTarget(repo: string, branch: string, config: FactoryConfig, log: (text: string) => void = console.error): () => Promise<void>
```

`MergeInput.refreshTarget` for a landing on `branch`: only fast-forwards it. A problem is logged only, the landing goes on
with the local branch.

**`rejectingLines`** · `packages/agent-factory/src/task/state.ts:469-474` · function · ×1 files · ×1 uses

```ts
export function rejectingLines(findings: readonly Finding[]): string
```

The blocker and major findings, one line each.

**`requireRunnerStarted`** · `packages/agent-factory/src/task/launch.ts:290-302` · function · ×1 files · ×2 uses

```ts
export async function requireRunnerStarted(record: TaskRecord, statesBefore: number, signal?: AbortSignal): Promise<void>
```

After a command that starts the task's runner: waits until the session has more than `statesBefore` `factory-state`
entries (the runner runs) or the runner ended without one (`failed`, `runnerStartFailure`). A runner still
alive after `RUNNER_START_WAIT_MS` or waiting for a pi-slot counts as started; `signal` ends the wait.

**`restoreEnv`** · `packages/agent-factory/src/task/core-test-kit.ts:587-590` · function · ×1 files · ×1 uses

```ts
export function restoreEnv(saved: NodeJS.ProcessEnv): void
```

Sets the environment back to `saved`: a variable set since is removed.

**`rests`** · `packages/agent-factory/src/task/task-views.ts:452-454` · function · ×1 files · ×1 uses

```ts
export function rests(view: TaskView): boolean
```

No runner lives and nothing moves the task on by itself: its state is a resting one, or it is interrupted. A task
waiting for the factory (`isFactoryTurn`: its wave's reviewer) does not rest.

**`resumeAnswered`** · `packages/agent-factory/src/task/ops.ts:160-163` · function · ×1 files · ×1 uses

```ts
export function resumeAnswered(deps: OpsDeps, current: Snapshot): void
```

The message that answers the open question: the coder continues the same round. Unlike `startRun` it opens no round
(the run's budget stays spent) and `openRun` does not come first, so the worktree is neither squashed nor rebased.

**`resumeTask`** · `packages/agent-factory/src/task/ops.ts:486-499` · function · ×1 files · ×1 uses

```ts
export async function resumeTask(deps: OpsDeps, current: Snapshot): Promise<void>
```

A task the session went down under: a merge that landed is recorded, anything else ends `blocked`/`interrupted`. A
rebase a dead merge leaves in progress is aborted. When whether the merge landed cannot be told (git or factory.yaml
fails), the task ends `blocked` with an `infra:` reason instead: reading it as not landed would retry a landed merge.

**`routeMessage`** · `packages/agent-factory/src/task/ops.ts:219-230` · function · ×1 files · ×1 uses

```ts
export async function routeMessage(deps: OpsDeps, current: Snapshot, waveId: () => Promise<string | null>): Promise<MessageRoute>
```

Routes a message to the task `current`; the one place that decides it for both coder hosts. `waveId` is asked only
for a resting task. A resting task's run is checked (`openRun`) here, which throws what `openRun` throws.

**`runReviewBrowser`** · `packages/agent-factory/src/task/review-browser.ts:101-143` · function · ×1 files · ×1 uses

```ts
export async function runReviewBrowser(call: BrowserCall, value: ReviewValue, exec: Exec, cwd: string): Promise<{ text: string; isError: boolean }>
```

Runs one reviewer browser call on the preview; refused before agent-browser runs when it would leave it.

**`runTaskVerb`** · `packages/agent-factory/src/task/ops.ts:373-385` · function · ×1 files · ×1 uses

```ts
export async function runTaskVerb(deps: OpsDeps, args: string): Promise<OpResult>
```

A `/factory` task verb (`args` without `/factory`): start, init, retry, cancel, reviewed.

**`runnerStartFailure`** · `packages/agent-factory/src/task/launch.ts:280-283` · function · ×1 files · ×2 uses

```ts
export async function runnerStartFailure(what: string, root: string, logPath: string, reason?: string): Promise<FactoryError>
```

A runner of `what` that did not start from the factory root `root`: `reason`, else the error its latest start logged at `logPath`.

**`scratch`** · `packages/agent-factory/src/task/core-test-kit.ts:429` · constant · ×1 files · ×1 uses

```ts
export let scratch: string
```

**`sendCommand`** · `packages/agent-factory/src/task/launch.ts:310-327` · function · ×1 files · ×1 uses

```ts
export async function sendCommand(record: TaskRecord, message: string, env: RunnerEnv = process.env): Promise<void>
```

Starts `bun runner.ts` of the task's factory root (`taskFactoryRoot`) for `message` (`startLoggedRunner`), output appended
to the task's log, with `env` (default `process.env`) plus the lock path, the task's wave (`TASK_WAVE_ENV`, which the
runner pokes when it ends with the task at rest). The caller holds the task lock (`lockTask`): it passes to the
runner, which removes it when it exits.

**`sendToRestingTask`** · `packages/agent-factory/src/task/task-steps.ts:33-36` · function · ×1 files · ×1 uses

```ts
export async function sendToRestingTask(record: TaskRecord, message: string, env: RunnerEnv | undefined): Promise<void>
```

A command for a task at rest goes through a new runner; the last one must have ended first.

**`sessionTask`** · `packages/agent-factory/src/task/tasks.ts:205-207` · function · ×1 files · ×1 uses

```ts
export async function sessionTask(sessionId: string): Promise<TaskRecord | undefined>
```

The record of the task whose Pi session is `sessionId`. Reads every record: for a user's own Pi, which knows no task id; else `readTask`.

**`setMachine`** · `packages/agent-factory/src/task/core-test-kit.ts:454-457` · function · ×1 files · ×1 uses

```ts
export function setMachine(settings: Partial<MachineSettings>, dir = caseDir): void
```

Points this process and what it starts to a machine file in `dir` that holds `settings`, with `TEST_FOLDERS` pi-slots unless they say otherwise.

**`settleRun`** · `packages/agent-factory/src/task/ops.ts:359-370` · function · ×1 files · ×1 uses

```ts
export function settleRun(deps: OpsDeps, current: Snapshot, ended: State | undefined, aborted: boolean): boolean
```

Rests the task after its coder run ended for good: `ended` is the state the run's round steps left (undefined: none
ran or a later entry moved it), `aborted` whether the run was aborted. True when the round passed and its merge is
due: the caller starts `finishMerge`.

**`signalTaskChanged`** · `packages/agent-factory/src/task/tasks.ts:120-126` · function · ×1 files · ×1 uses

```ts
export function signalTaskChanged(id: string): void
```

Tells watchers of `tasksDir()` to read the task again; call it once the news can be read in the task's log.
Never throws: the entry is recorded, a failed signal is only logged.

**`squashSubjects`** · `packages/agent-factory/src/task/merge.ts:451-454` · function · ×1 files · ×1 uses

```ts
export async function squashSubjects(exec: Exec, root: string, onto: string, head: string): Promise<string[]>
```

The subjects a squash lists: `onto..head` oldest first, without merges and stack commits (a conflict task's replaced head sits on one).

**`startLandHook`** · `packages/agent-factory/src/task/land-hook.ts:124-135` · function · ×1 files · ×1 uses

```ts
export async function startLandHook(hook: LandHook, env: RunnerEnv): Promise<void>
```

Starts the detached runner of `hook` in its repository with `env` plus `landHookEnv`, once per landing. Nothing to
run or tell (no commands, no refused push): no start.

**`startLoggedRunner`** · `packages/agent-factory/src/task/launch.ts:262-270` · function · ×1 files · ×1 uses

```ts
export async function startLoggedRunner(runner: Parameters<typeof startRunner>[0]): Promise<void>
```

`startRunner` with this start's output under a heading of its own in the log.

**`startPlanStore`** · `packages/agent-factory/src/task/core-test-kit.ts:799-801` · function · ×1 files · ×1 uses

```ts
export async function startPlanStore(repo: string): Promise<PlanState>
```

A plan store of `repo` (its own brainstorm) as the approval creates it, without its plan record.

**`startRun`** · `packages/agent-factory/src/task/ops.ts:142-148` · function · ×1 files · ×1 uses

```ts
export function startRun(deps: OpsDeps, current: Snapshot, trigger: Trigger, { conflict }: RunOpening): void
```

**`stateEntry`** · `packages/agent-factory/src/task/core-test-kit.ts:693` · constant · ×1 files · ×2 uses

```ts
export const stateEntry
```

The state entry of a written session: `gates` is why the fake `pi` leaves a started task `blocked`.

**`syncDraft`** · `packages/agent-factory/src/task/worktree-sync.ts:26` · constant · ×1 files · ×1 uses

```ts
export const syncDraft
```

The message that carries `content`, what the coder must read of a sync.

**`taskByIdOrPrefix`** · `packages/agent-factory/src/task/tasks.ts:198-202` · function · ×1 files · ×1 uses

```ts
export async function taskByIdOrPrefix(id: string): Promise<TaskRecord>
```

The record of the task whose id is `id` or starts with it, reading only the records that match; errors as `byId`.

**`taskDiff`** · `packages/agent-factory/src/task/task-steps.ts:16-26` · function · ×1 files · ×1 uses

```ts
export async function taskDiff(record: TaskRecord): Promise<{ base: string; diff: string; files: Awaited<ReturnType<typeof diffFileCounts>> }>
```

`tasks.diff`: the patch of the task's branch against `base`, the commit its reviewer's diff starts at (`taskBase`), and its files' counts.

**`taskFiles`** · `packages/agent-factory/src/task/ops.ts:166-170` · function · ×1 files · ×1 uses

```ts
export function taskFiles(deps: OpsDeps, task: Task): Promise<TaskFiles>
```

The rules of the current run, read once per run from the task's base.

**`taskLogPath`** · `packages/agent-factory/src/task/tasks.ts:103-105` · function · ×1 files · ×1 uses

```ts
export function taskLogPath(id: string): string
```

Where the detached runner of a task writes its stdout and stderr.

**`taskSpan`** · `packages/agent-factory/src/task/task-views.ts:322-325` · function · ×1 files · ×1 uses

```ts
export function taskSpan(view: TaskView): GraphSpan
```

From its launch to its last state entry while it rests (done, cancelled or blocked, not interrupted), else open.

**`taskStart`** · `packages/agent-factory/src/task/tasks.ts:151-156` · function · ×1 files · ×1 uses

```ts
export async function taskStart(record: Pick<TaskRecord, "id" | "start">): Promise<string>
```

The task's `/factory start ...` command, sent again by a retry of a task without a state: the record's own `start`, else the content of `<id>.start`; an empty one counts as missing.

**`worktreeRefusal`** · `packages/agent-factory/src/task/worktree-sync.ts:80-85` · function · ×1 files · ×1 uses

```ts
export function worktreeRefusal(tool: string, paths: readonly string[], cwd: string): string | null
```

Why the call of `tool` writing `paths` must not run: one lies outside the worktree `cwd`; null when it may.

**`worktreeSection`** · `packages/agent-factory/src/task/ops.ts:114-117` · function · ×1 files · ×1 uses

```ts
export async function worktreeSection(cwd: string): Promise<string>
```

The task worktree section of the coder's context: where its work goes.

**`writeCommitMessage`** · `packages/agent-factory/src/task/commit-writer.ts:56-80` · function · ×1 files · ×1 uses

```ts
export async function writeCommitMessage(input: CommitWriterLaunch): Promise<CommitWriterRun>
```

One run of the committer on `input.diff`: its message, the launch it ran with and the usage of its messages.

**`writeFakePi`** · `packages/agent-factory/src/task/core-test-kit.ts:377-381` · function · ×1 files · ×1 uses

```ts
export function writeFakePi(bin: string): void
```

Writes the fake `pi` into `bin` (put it first on PATH).

**`writeSession`** · `packages/agent-factory/src/task/core-test-kit.ts:753-758` · function · ×1 files · ×1 uses

```ts
export function writeSession(record: TaskRecord, entries: object[]): string
```

**`writeTaskStart`** · `packages/agent-factory/src/task/tasks.ts:146-148` · function · ×1 files · ×1 uses

```ts
export async function writeTaskStart(id: string, command: string): Promise<void>
```

Stores the `/factory start ...` command of a new task; call it before its first `writeTask`: no record exists without one.
