# `packages/agent-factory/src/base`

Shared groundwork of the whole factory: running commands, git, locks, background processes, settings and stored facts.

Tasks, waves (groups of tasks run together) and plans all start processes, work in git worktrees and read a repository's rules. Keeping that here gives every area the same answer to which settings apply and whether a process is still alive, and one rule for what a task changed; the `tasks.diff` action does not follow that rule for a task started on other tasks' unmerged changes and shows those too. A task is held to the checks and protected paths of the `factory.yaml` in its base commit, so its coder cannot change them; the settings and finding categories (what agents may report as a finding) in that file count only as committed on the default branch. A committed `factory.yaml` with a key the running code does not know is refused, except in a wave's runner or the runner of one of its tasks whose release is no longer the current one: there such keys are ignored, also where they stand for a gate, and noted to the supervisor.

Long work runs in a runner, a background process that outlives its caller: the starter takes a pid lock, spawns the runner and hands it the lock, so no second one starts in between, and a failed start releases the lock. Each such start also starts the machine sampler unless one runs or `FACTORY_MACHINE_SAMPLER=off` is set; it records the machine's load and ends by itself once the factory has been idle for a while. The runner that brings worktrees up to a moved branch is an exception: it is spawned without a lock and without the sampler. A runner inherits only the environment variables on harness-bridge's allow-list (`runnerEnv` in `run.ts`), so no secret of whoever called the factory reaches it or what it starts. An agent session may see its workspace read-only, and what it starts inherits that view: `read-only-view.ts` has the user manager run the factory's own work outside it, a runner as well as a command or tool call, which fails where a repository is mounted read-only and this is not possible. Commands a runner starts through `run.ts` get process groups of their own, so a cancel or timeout ends what stays in that group; measured heavy commands such as test runs go through `machine-usage.ts`, which with systemd gives each a control group, records its cost and ends what it left running. A background job writes its end before it gives up the lock, so one whose runner died reads as interrupted. The runners' locks, machine configuration, run measurements, the job records of the architect agent and the record of landed commits (who made a commit that reached a target) lie in the factory's home folder, plans and their facts in memory stores.

A landing with a clean history leaves a branch's own commits out of the target's history; git commands run through `run.ts` read the factory's replace refs and so still take that branch for merged. `agent-values.ts` holds the one table of the names of the values the factory hands to an agent's tools, hooks and shell, and reads them from the thread's record; `agentChildEnv` drops those names from what a child process inherits and sets the thread's own values.

## Boundaries

- Lowest area of the factory: apart from its tests it imports no other area of src/, and of the files directly in src/ only the published answers.ts and, as a type, a schema of answer-schemas.ts; names another area needs too, such as the path of a wave's lock, are therefore defined here
- Every other area of the factory may import it
- spawn.ts imports only Node built-ins, control-group.ts, read-only-view.ts and machine-settings/browser-scope, which load nothing further at run time, and store.ts nothing heavy, because a task's runner loads them
- util.ts imports only Node built-ins, memory-store, harness-bridge/schema and types of answers.ts and answer-schemas.ts, so that every module can import it

## Where to change

- Add or change a key of factory.yaml: `packages/agent-factory/src/base/config.ts`, `packages/agent-factory/src/base/factory.template.yaml`
- Add a factory setting, or change which model tier a role may run on: `packages/agent-factory/src/base/settings.ts`
- Change how the environment of gates, hooks and runners is built (the allow-list of names is harness-bridge's handedOnEnvironment.ts): `packages/agent-factory/src/base/lock.ts`, `packages/agent-factory/src/base/run.ts`
- Change how a dead, stale or interrupted background process is recognized: `packages/agent-factory/src/base/job.ts`, `packages/agent-factory/src/base/lock.ts`
- Record a new measurement for the statistics: `packages/agent-factory/src/base/control-group.ts`, `packages/agent-factory/src/base/machine-usage.ts`, `packages/agent-factory/src/base/run-facts.ts`
- Follow a change of memory-store's file or text format: `packages/agent-factory/src/base/store-test-kit.ts`, `packages/agent-factory/src/base/store.ts`

## Parent

- [`packages/agent-factory/src/`](../src.md)

## Contents

| Name                                                             | Description |
| ---------------------------------------------------------------- | --- |
| [`agent-values.ts`](base/agent-values.ts.md)                     | Names the values the factory gives each agent, such as its role and task, and reads them for tools, hooks and shell. |
| [`base-test-kit.ts`](base/base-test-kit.ts.md)                   | Test helpers shared by all of the factory's tests: git fixtures, a fake Pi engine, fake releases and fake quota. |
| [`card.ts`](base/card.ts.md)                                     | Defines the card: the one data shape in which every factory event is shown to people and clients. |
| [`config.ts`](base/config.ts.md)                                 | Reads and checks a repository's factory.yaml and its role prompts, the rules a factory task is held to. |
| [`control-group.ts`](base/control-group.ts.md)                   | Reads from Linux control groups how much CPU and memory the factory's processes use, and names those groups |
| [`decision-ask.ts`](base/decision-ask.ts.md)                     | Defines the fields of a structured question an agent asks for a decision, and checks them. |
| [`dependency-checkouts.ts`](base/dependency-checkouts.ts.md)     | Gives a wave's worktrees read-only checkouts of the other repositories its plan depends on. |
| [`draft.ts`](base/draft.ts.md)                                   | Drafts a first factory.yaml for a repository from the shipped template. |
| [`engine.ts`](base/engine.ts.md)                                 | Connects a factory process to the machine's Pi engine, the service that runs agent threads. |
| [`factory.template.yaml`](base/factory.template.yaml.md)         | Commented starting point for a repository's factory.yaml: its checks, hooks and factory settings. |
| [`git-rules.ts`](base/git-rules.ts.md)                           | Decides which git commands an agent's git tool may run: read-only ones, with no option that writes or starts a program. |
| [`git.ts`](base/git.ts.md)                                       | The factory's git layer: reads branches, diffs and task state, snapshots and merges work and removes worktrees. |
| [`home.ts`](base/home.ts.md)                                     | Says where the factory keeps its state on this machine and records which repositories are registered with it. |
| [`job.ts`](base/job.ts.md)                                       | The shared lifecycle of detached background jobs: start, state, listing, stop and the runner's end. |
| [`landed-commits.ts`](base/landed-commits.ts.md)                 | The record of landed commits: leads from a commit on a target branch to who made it. |
| [`lock.ts`](base/lock.ts.md)                                     | Pid locks of the factory's background runners and the one way such a runner is started. |
| [`machine-sampler-runner.ts`](base/machine-sampler-runner.ts.md) | Background process that records the machine's load at a fixed interval while the factory works |
| [`machine-sampler.ts`](base/machine-sampler.ts.md)               | Defines what a sample of the machine's load holds and starts the one background process that takes them |
| [`machine-usage.ts`](base/machine-usage.ts.md)                   | Runs a heavy command such as a test run and records how much CPU time and memory it used. |
| [`models.ts`](base/models.ts.md)                                 | Keeps the user's list of models the factory may use, and the /factory models command that edits it. |
| [`pi-events.ts`](base/pi-events.ts.md)                           | Reads an agent run's event stream to recognise its answers and whether it ended on a provider's rate limit. |
| [`read-only-view.ts`](base/read-only-view.ts.md)                 | Lets the factory's own commands leave a session's read-only view of its workspace by running them as a user service. |
| [`release-call.ts`](base/release-call.ts.md)                     | Runs a factory action in a fresh process with the code of a chosen factory release |
| [`release-roots.ts`](base/release-roots.ts.md)                   | Tells which release of the factory runs, which one new runners start from and which commits it still lacks. |
| [`release-users.ts`](base/release-users.ts.md)                   | Tracks which running processes use which published release of the factory, so none in use is deleted |
| [`run-facts.ts`](base/run-facts.ts.md)                           | Records and reads the measurements of factory runs: launches, context sizes, gates, waits and machine use. |
| [`run.ts`](base/run.ts.md)                                       | Runs the factory's external commands (gates, hooks, git) with timeouts, cancelling and a clean environment. |
| [`session-move.ts`](base/session-move.ts.md)                     | Lets a Pi agent session resume in another work folder without losing its prompt cache. |
| [`settings.ts`](base/settings.ts.md)                             | Defines the factory's settings and resolves them: per repository, per task, and per machine for its agents. |
| [`spawn.ts`](base/spawn.ts.md)                                   | Starts and stops the factory's background processes so that they survive their caller, and limits its browsers' CPU use. |
| [`store-test-kit.ts`](base/store-test-kit.ts.md)                 | Test helper that fills and reads memory stores directly on disk and gives a test file a scratch home for them. |
| [`store.ts`](base/store.ts.md)                                   | The factory's access to memory stores, where plans, briefs and their facts are kept. |
| [`thread-record.ts`](base/thread-record.ts.md)                   | Says where an engine thread's record file lies and which environment variable points an agent's commands to it. |
| [`util.ts`](base/util.ts.md)                                     | Small helpers shared by the whole factory: its error type, undo reporting, id lookup, text formats and usage sums. |

## Entry points

- [`packages/agent-factory/src/base/machine-sampler-runner.ts`](base/machine-sampler-runner.ts.md) — Process of the machine sampler, started with bun by the factory itself

## Imports from

- [`packages/agent-factory/src/`](../src.md)
- [`packages/harness-bridge/src/pi/`](../../harness-bridge/src/pi.md)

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
- [`packages/agent-factory/src/pool/`](pool.md)
- [`packages/agent-factory/src/scenarios/`](scenarios.md)
- [`packages/agent-factory/src/stats/`](stats.md)
- [`packages/agent-factory/src/task/`](task.md)
- [`packages/agent-factory/src/views/`](views.md)
- [`packages/agent-factory/src/wave/`](wave.md)
- [`packages/agent-factory/src/wave-graph/`](wave-graph.md)
- [`packages/agent-factory/src/workspace/`](workspace.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FactoryError`](base/util.ts.md#interface-FactoryError) | class | ×112 | ×391 | One sentence with a code, one of `FACTORY_ERROR_CODES`. | `packages/agent-factory/src/base/util.ts:42-51` |
| [`errorText`](base/util.ts.md#interface-errorText) | function | ×94 | ×231 |  | `packages/agent-factory/src/base/util.ts:79-81` |
| [`runCommand`](base/run.ts.md#interface-runCommand) | constant | ×59 | ×303 | Runs one command in its own process group, nothing can cancel it. For callers that need no `CommandRunner`. | `packages/agent-factory/src/base/run.ts:207` |
| [`git`](base/git.ts.md#interface-git) | function | ×49 | ×202 | Stdout of `git &lt;args>` in `cwd`, trimmed. Throws with the end of the output when git fails, with the exit code when it… | `packages/agent-factory/src/base/git.ts:34-42` |
| [`short`](base/util.ts.md#interface-short) | function | ×48 | ×207 | An id as the views show it: its first 8 characters. | `packages/agent-factory/src/base/util.ts:185-187` |
| [`factoryHome`](base/home.ts.md#interface-factoryHome) | function | ×39 | ×45 | The folder of the factory's machine state, its links followed: a session harness-bridge launched has an agent dir of… | `packages/agent-factory/src/base/home.ts:21-24` |
| [`RunnerEnv`](base/spawn.ts.md#interface-RunnerEnv) | type | ×36 | ×106 | The environment of the runners a caller starts (`process.env` when it gives none). | `packages/agent-factory/src/base/spawn.ts:23` |
| [`ifMissing`](base/util.ts.md#interface-ifMissing) | re-export | ×36 | ×69 |  | `packages/agent-factory/src/base/util.ts:16` |
| [`writeAtomic`](base/util.ts.md#interface-writeAtomic) | re-export | ×33 | ×43 |  | `packages/agent-factory/src/base/util.ts:16` |
| [`AGENT_VALUE`](base/agent-values.ts.md#interface-AGENT_VALUE) | constant | ×29 | ×111 |  | `packages/agent-factory/src/base/agent-values.ts:14-49` |
| [`oneLine`](base/util.ts.md#interface-oneLine) | function | ×24 | ×47 | One line: each newline with the whitespace around it becomes one space (git output in an error). | `packages/agent-factory/src/base/util.ts:167-169` |
| [`card`](base/card.ts.md#interface-card) | function | ×21 | ×77 | The card with no undefined field, no empty list and no empty text, inside its specifications too. | `packages/agent-factory/src/base/card.ts:82-87` |
| [`Exec`](base/run.ts.md#interface-Exec) | type | ×19 | ×57 |  | `packages/agent-factory/src/base/run.ts:102` |
| [`isRecord`](base/util.ts.md#interface-isRecord) | function | ×18 | ×45 |  | `packages/agent-factory/src/base/util.ts:109-111` |
| [`withLock`](base/lock.ts.md#interface-withLock) | re-export | ×18 | ×22 |  | `packages/agent-factory/src/base/lock.ts:20` |
| [`isAncestor`](base/git.ts.md#interface-isAncestor) | function | ×17 | ×34 | Whether `ancestor` is an ancestor of (or is) `commit`. Throws when git fails otherwise. | `packages/agent-factory/src/base/git.ts:306-310` |
| [`unlessRemoved`](base/util.ts.md#interface-unlessRemoved) | function | ×16 | ×19 | What `read` answers, null when what it names was removed. | `packages/agent-factory/src/base/util.ts:54-61` |
| [`FactoryCard`](base/card.ts.md#interface-FactoryCard) | interface | ×15 | ×65 | Version 1 (contract `cards`). A renderer ignores fields it does not know. | `packages/agent-factory/src/base/card.ts:37-72` |
| [`RunFacts`](base/run-facts.ts.md#interface-RunFacts) | type | ×15 | ×28 |  | `packages/agent-factory/src/base/run-facts.ts:117-134` |
| [`plural`](base/util.ts.md#interface-plural) | function | ×15 | ×61 |  | `packages/agent-factory/src/base/util.ts:171-173` |
| [`nonEmpty`](base/util.ts.md#interface-nonEmpty) | function | ×14 | ×23 |  | `packages/agent-factory/src/base/util.ts:241-243` |
| [`recordRunFact`](base/run-facts.ts.md#interface-recordRunFact) | function | ×14 | ×17 | Appends one fact; never throws: a failed write is a tool failure of the factory and the caller goes on. | `packages/agent-factory/src/base/run-facts.ts:279-285` |
| [`isBusy`](base/util.ts.md#interface-isBusy) | re-export | ×13 | ×16 |  | `packages/agent-factory/src/base/util.ts:16` |
| [`loadTaskFiles`](base/config.ts.md#interface-loadTaskFiles) | function | ×13 | ×20 | `factory.yaml` and the role prompts of commit `base` in the repository of `root`. Throws on a `factory.yaml` that does… | `packages/agent-factory/src/base/config.ts:365-375` |
| [`primaryCheckout`](base/git.ts.md#interface-primaryCheckout) | function | ×13 | ×20 | Primary checkout of the repository `cwd` belongs to, and its git directory (where the merge lock lives). | `packages/agent-factory/src/base/git.ts:223-226` |
| [`unlockFile`](base/lock.ts.md#interface-unlockFile) | re-export | ×13 | ×22 |  | `packages/agent-factory/src/base/lock.ts:20` |
| [`lockHeld`](base/lock.ts.md#interface-lockHeld) | re-export | ×12 | ×15 |  | `packages/agent-factory/src/base/lock.ts:20` |
| [`FactoryConfig`](base/config.ts.md#interface-FactoryConfig) | interface | ×11 | ×26 |  | `packages/agent-factory/src/base/config.ts:35-83` |
| [`outputTail`](base/util.ts.md#interface-outputTail) | function | ×11 | ×17 | The trimmed end of a command's output, `"killed"` when it printed nothing. | `packages/agent-factory/src/base/util.ts:131-133` |
| [`resolveSettings`](base/settings.ts.md#interface-resolveSettings) | function | ×11 | ×13 | Each key: the last layer that sets it, else the table's default. `models` and `roles` merge per name over… | `packages/agent-factory/src/base/settings.ts:237-248` |
| [`memoryStoreRoot`](base/store.ts.md#interface-memoryStoreRoot) | function | ×10 | ×14 | Where memory-store keeps its stores: `MEMORY_STORE_ROOT`, else `~/.pi/memory_store`. | `packages/agent-factory/src/base/store.ts:19-21` |
| [`nulList`](base/git.ts.md#interface-nulList) | function | ×10 | ×13 |  | `packages/agent-factory/src/base/git.ts:61-63` |
| [`dollars`](base/util.ts.md#interface-dollars) | function | ×9 | ×47 | `$2.10`; `?` for an unknown cost. | `packages/agent-factory/src/base/util.ts:195-197` |
| [`ownFactoryRoot`](base/release-roots.ts.md#interface-ownFactoryRoot) | constant | ×9 | ×13 | The factory root of the running code. | `packages/agent-factory/src/base/release-roots.ts:55` |
| [`readJsonl`](base/util.ts.md#interface-readJsonl) | function | ×9 | ×12 | `jsonLines` of the file `path`; none when it does not exist. | `packages/agent-factory/src/base/util.ts:200-202` |
| [`JobKind`](base/job.ts.md#interface-JobKind) | interface | ×8 | ×8 | A kind of detached job; its own module (proofs, land hooks, scouts, architect) owns its paths and its record. | `packages/agent-factory/src/base/job.ts:21-36` |
| [`NO_USAGE`](base/util.ts.md#interface-NO_USAGE) | constant | ×8 | ×11 |  | `packages/agent-factory/src/base/util.ts:204` |
| [`addUsage`](base/util.ts.md#interface-addUsage) | function | ×8 | ×10 | `a` plus `b`, null when both are. | `packages/agent-factory/src/base/util.ts:207` |
| [`attemptUndo`](base/util.ts.md#interface-attemptUndo) | function | ×8 | ×19 | Runs one step of an undo or clean-up: a failure adds `what` with its error to `leftovers` instead of throwing. | `packages/agent-factory/src/base/util.ts:93-99` |
| [`currentFactoryRoot`](base/release-roots.ts.md#interface-currentFactoryRoot) | function | ×8 | ×12 | The factory root of the current release, also when its folder is gone (the start then fails naming it); without a… | `packages/agent-factory/src/base/release-roots.ts:58-63` |
| [`runJob`](base/job.ts.md#interface-runJob) | function | ×8 | ×8 | The runner process's main: `run` writes the kind's end, then the lock is given up and the process exits. | `packages/agent-factory/src/base/job.ts:125-135` |
| [`startJob`](base/job.ts.md#interface-startJob) | function | ×8 | ×9 | Starts job `id`'s runner under its lock: `declare` runs while this process holds it, `discard` undoes it when the… | `packages/agent-factory/src/base/job.ts:70-96` |
| [`CardRow`](base/card.ts.md#interface-CardRow) | type | ×7 | ×21 |  | `packages/agent-factory/src/base/card.ts:14` |
| [`closeEngine`](base/engine.ts.md#interface-closeEngine) | function | ×7 | ×8 | Ends this process's connection, if it made one; the engine service and its threads stay. | `packages/agent-factory/src/base/engine.ts:94-101` |
| [`fileStamp`](base/util.ts.md#interface-fileStamp) | function | ×7 | ×12 | What changes when a file is written: size and mtime; null when it is gone. | `packages/agent-factory/src/base/util.ts:19-22` |
| [`isCommitPresent`](base/git.ts.md#interface-isCommitPresent) | function | ×7 | ×10 | Whether the repository still has `commit`, a hash or a ref. | `packages/agent-factory/src/base/git.ts:323-325` |
| [`loadSettings`](base/config.ts.md#interface-loadSettings) | function | ×7 | ×7 | `committedSettings` without its source: what every reader of a repo's settings resolves over. | `packages/agent-factory/src/base/config.ts:412-414` |
| [`lockFile`](base/lock.ts.md#interface-lockFile) | re-export | ×7 | ×7 |  | `packages/agent-factory/src/base/lock.ts:20` |
| [`readJob`](base/job.ts.md#interface-readJob) | function | ×7 | ×9 |  | `packages/agent-factory/src/base/job.ts:98-103` |
| [`snapshotTree`](base/git.ts.md#interface-snapshotTree) | function | ×7 | ×8 | Tree id of the working tree of `root` as it is now: tracked and untracked files, ignored ones left out; under… | `packages/agent-factory/src/base/git.ts:252-270` |
| [`CommandResult`](base/run.ts.md#interface-CommandResult) | interface | ×6 | ×11 |  | `packages/agent-factory/src/base/run.ts:88-100` |
| [`LaunchFact`](base/run-facts.ts.md#interface-LaunchFact) | type | ×6 | ×16 |  | `packages/agent-factory/src/base/run-facts.ts:38-47` |
| [`PiEvent`](base/pi-events.ts.md#interface-PiEvent) | type | ×6 | ×22 | One object of an agent's event stream. | `packages/agent-factory/src/base/pi-events.ts:9` |
| [`byId`](base/util.ts.md#interface-byId) | function | ×6 | ×6 | The item whose id is `id` or starts with it; an empty id is `invalid`, none `not_found`, several `invalid`. | `packages/agent-factory/src/base/util.ts:230-239` |
| [`checkedOutBranch`](base/git.ts.md#interface-checkedOutBranch) | function | ×6 | ×6 | The short name of the branch checked out in `cwd`: a linked worktree answers its own. | `packages/agent-factory/src/base/git.ts:54-59` |
| [`connectEngine`](base/engine.ts.md#interface-connectEngine) | function | ×6 | ×6 | The engine of this process; null when it cannot be reached. | `packages/agent-factory/src/base/engine.ts:55-68` |
| [`duration`](base/util.ts.md#interface-duration) | function | ×6 | ×37 | Milliseconds as whole minutes, rounded: `41m`, `1h06m`. | `packages/agent-factory/src/base/util.ts:161-164` |
| [`isSandboxCall`](base/run.ts.md#interface-isSandboxCall) | function | ×6 | ×8 | Whether a sandbox calls: the call answers from what is recorded and leaves catching up to the next normal call. | `packages/agent-factory/src/base/run.ts:47-49` |
| [`roleTier`](base/settings.ts.md#interface-roleTier) | function | ×6 | ×6 | The tier `role` runs on. `tier`: a task's `model`, one of `roles.coder` (refused otherwise), absent its last. | `packages/agent-factory/src/base/settings.ts:252-258` |
| [`snapshotCommit`](base/git.ts.md#interface-snapshotCommit) | function | ×6 | ×7 | The working tree of `root` (`snapshotTree`) as a commit on HEAD; no branch, index or file is touched. | `packages/agent-factory/src/base/git.ts:273-277` |
| [`timedOut`](base/run.ts.md#interface-timedOut) | function | ×6 | ×6 | Records that `what` ran into its limit `ms`; answers it as text for the step's error. | `packages/agent-factory/src/base/run.ts:116-119` |
| [`treeDiff`](base/git.ts.md#interface-treeDiff) | function | ×6 | ×8 | The tree `tree` (`snapshotTree`: untracked files included) against `base`. `LOCKFILES` go last in the patch. | `packages/agent-factory/src/base/git.ts:448-460` |
| [`waveLockPath`](base/home.ts.md#interface-waveLockPath) | function | ×6 | ×15 | The wave runner's lock: whoever holds it is the wave's one runner. | `packages/agent-factory/src/base/home.ts:64-66` |
| [`GateFact`](base/run-facts.ts.md#interface-GateFact) | type | ×5 | ×18 |  | `packages/agent-factory/src/base/run-facts.ts:61-73` |
| [`RuntimeSpan`](base/run-facts.ts.md#interface-RuntimeSpan) | type | ×5 | ×9 |  | `packages/agent-factory/src/base/run-facts.ts:55-59` |
| [`TaskDiff`](base/git.ts.md#interface-TaskDiff) | interface | ×5 | ×12 |  | `packages/agent-factory/src/base/git.ts:438-445` |
| [`agentEngine`](base/engine.ts.md#interface-agentEngine) | function | ×5 | ×7 | The engine an agent runs on. | `packages/agent-factory/src/base/engine.ts:42-52` |
| [`appendToolFailure`](base/run-facts.ts.md#interface-appendToolFailure) | function | ×5 | ×5 |  | `packages/agent-factory/src/base/run-facts.ts:188-192` |
| [`git`](base/base-test-kit.ts.md#interface-git) | function | ×5 | ×34 |  | `packages/agent-factory/src/base/base-test-kit.ts:95-97` |
| [`kiloTokens`](base/util.ts.md#interface-kiloTokens) | function | ×5 | ×11 | `115k`. | `packages/agent-factory/src/base/util.ts:190-192` |
| [`mergeTrees`](base/git.ts.md#interface-mergeTrees) | function | ×5 | ×10 | `git merge-tree --write-tree` of `theirs` onto `ours` from `base` (commits or trees): the tree and the conflicting… | `packages/agent-factory/src/base/git.ts:135-142` |
| [`onPath`](base/spawn.ts.md#interface-onPath) | function | ×5 | ×6 | `Bun.which` reads the PATH the process started with unless it is given the current one. | `packages/agent-factory/src/base/spawn.ts:26-28` |
| [`readRunFacts`](base/run-facts.ts.md#interface-readRunFacts) | function | ×5 | ×6 | The recorded facts of one wave (plus the spec inputs of the plan its `wave` fact names, and its sessions' context… | `packages/agent-factory/src/base/run-facts.ts:379-395` |
| [`registerRepo`](base/home.ts.md#interface-registerRepo) | function | ×5 | ×5 | Registers `repo` (a primary checkout): its registration file, empty. | `packages/agent-factory/src/base/home.ts:83-85` |
| [`registeredRepos`](base/home.ts.md#interface-registeredRepos) | function | ×5 | ×8 | The registered repositories, sorted. | `packages/agent-factory/src/base/home.ts:88-93` |
| [`repoDirName`](base/home.ts.md#interface-repoDirName) | function | ×5 | ×5 | Pi's directory name of a path (`/a/b` -> `--a-b--`): one sessions folder per repository, as genai-host names it. | `packages/agent-factory/src/base/home.ts:69-71` |
| [`startInRelease`](base/release-call.ts.md#interface-startInRelease) | function | ×5 | ×8 | Does the work of the starting `action` in the release at `root`: `startHere` when that is the running code, else that… | `packages/agent-factory/src/base/release-call.ts:67-72` |
| [`taskBase`](base/git.ts.md#interface-taskBase) | function | ×5 | ×10 | The commit the task's own change sits on: its stack commit, else the merge base of HEAD and its target branch. What is… | `packages/agent-factory/src/base/git.ts:381-388` |
| [`wavePath`](base/home.ts.md#interface-wavePath) | function | ×5 | ×13 | The wave's log, behind the link `&lt;wavesDir>/&lt;id>` to its home. | `packages/agent-factory/src/base/home.ts:51-53` |
| [`ASSIGNMENT_ENV`](base/thread-record.ts.md#interface-ASSIGNMENT_ENV) | constant | ×4 | ×7 | Set only in the environment of a factory agent's commands: the absolute path of the assignment file. | `packages/agent-factory/src/base/thread-record.ts:9` |
| [`CONFIG_PATH`](base/git.ts.md#interface-CONFIG_PATH) | constant | ×4 | ×19 | The factory's configuration of a repository, read from its commits (`config.ts`). | `packages/agent-factory/src/base/git.ts:28` |
| [`CommandRunner`](base/run.ts.md#interface-CommandRunner) | class | ×4 | ×5 |  | `packages/agent-factory/src/base/run.ts:209-239` |
| [`FactoryErrorCode`](base/util.ts.md#interface-FactoryErrorCode) | type | ×4 | ×3 |  | `packages/agent-factory/src/base/util.ts:28` |
| [`HandOverFact`](base/run-facts.ts.md#interface-HandOverFact) | type | ×4 | ×13 | How one opened turn's hand-over ended (contract hand-over-build). | `packages/agent-factory/src/base/run-facts.ts:93-106` |
| [`abortLeftoverRebase`](base/git.ts.md#interface-abortLeftoverRebase) | function | ×4 | ×5 | Aborts a rebase that a killed merge left behind in `root`. `exec` must be one a cancel does not stop. | `packages/agent-factory/src/base/git.ts:433-436` |
| [`agentChildEnv`](base/agent-values.ts.md#interface-agentChildEnv) | function | ×4 | ×6 | The environment of a child process an extension starts: the pi's own, its agent values from the assignment. | `packages/agent-factory/src/base/agent-values.ts:104-108` |
| [`agentValue`](base/agent-values.ts.md#interface-agentValue) | function | ×4 | ×20 |  | `packages/agent-factory/src/base/agent-values.ts:78-82` |
| [`cacheHitRate`](base/util.ts.md#interface-cacheHitRate) | function | ×4 | ×4 | Cache reads over all input tokens (input + cacheRead + cacheWrite), 0..1; null without input tokens. | `packages/agent-factory/src/base/util.ts:216-220` |
| [`contentText`](base/util.ts.md#interface-contentText) | function | ×4 | ×5 | The text of a message's or tool result's content. | `packages/agent-factory/src/base/util.ts:114-121` |
| [`isAssistantEnd`](base/pi-events.ts.md#interface-isAssistantEnd) | constant | ×4 | ×4 |  | `packages/agent-factory/src/base/pi-events.ts:13` |
| [`isTaskRole`](base/run-facts.ts.md#interface-isTaskRole) | function | ×4 | ×5 | Whether an agent of `role` works on one task. | `packages/agent-factory/src/base/run-facts.ts:206-208` |
| [`lockHolderPid`](base/lock.ts.md#interface-lockHolderPid) | re-export | ×4 | ×4 |  | `packages/agent-factory/src/base/lock.ts:20` |
| [`mergeCommit`](base/git.ts.md#interface-mergeCommit) | function | ×4 | ×4 | The commit merging `theirs` into `ours` (first parent `ours`), built without a worktree; null with the conflicting… | `packages/agent-factory/src/base/git.ts:149-153` |
| [`procAlive`](base/lock.ts.md#interface-procAlive) | re-export | ×4 | ×4 |  | `packages/agent-factory/src/base/lock.ts:20` |
| [`procStart`](base/lock.ts.md#interface-procStart) | re-export | ×4 | ×5 |  | `packages/agent-factory/src/base/lock.ts:20` |
| [`recordLandedCommits`](base/landed-commits.ts.md#interface-recordLandedCommits) | function | ×4 | ×4 | Appends those not recorded yet (same `repo` and `commit`), so a landing that is finished later records once. `at` is… | `packages/agent-factory/src/base/landed-commits.ts:38-55` |
| [`releaseOfPath`](base/release-roots.ts.md#interface-releaseOfPath) | function | ×4 | ×5 | The commit of the release that holds `path`, null for a path outside every release. | `packages/agent-factory/src/base/release-roots.ts:27-29` |
| [`removeWorktree`](base/git.ts.md#interface-removeWorktree) | function | ×4 | ×6 | Removes the worktree `path` of `repo` whatever it holds: its package snapshots, its folder (also one git left behind)… | `packages/agent-factory/src/base/git.ts:574-582` |
| [`until`](base/base-test-kit.ts.md#interface-until) | function | ×4 | ×6 |  | `packages/agent-factory/src/base/base-test-kit.ts:146-152` |
| [`wavesDir`](base/home.ts.md#interface-wavesDir) | function | ×4 | ×18 | What runs of every wave: the links to the waves' homes, their runners' logs and locks, their markers. | `packages/agent-factory/src/base/home.ts:46-48` |
| [`withLeftovers`](base/util.ts.md#interface-withLeftovers) | function | ×4 | ×6 | `error` itself, its message now also naming what an undo after it left over; its class and code stay. | `packages/agent-factory/src/base/util.ts:102-107` |
| [`worktreeChanges`](base/git.ts.md#interface-worktreeChanges) | function | ×4 | ×8 | True when tracked files in `root` differ from HEAD, staged or not; with `untracked`, also untracked files that are not… | `packages/agent-factory/src/base/git.ts:423-425` |
| [`AgentValueName`](base/agent-values.ts.md#interface-AgentValueName) | type | ×3 | ×4 |  | `packages/agent-factory/src/base/agent-values.ts:51` |
| [`GIT_ENV`](base/base-test-kit.ts.md#interface-GIT_ENV) | constant | ×3 | ×5 | The git identity and config every fixture runs git with. | `packages/agent-factory/src/base/base-test-kit.ts:86-93` |
| [`LANDED_HISTORY_MERGE`](base/run.ts.md#interface-LANDED_HISTORY_MERGE) | constant | ×3 | ×4 | The merge to tell an agent or person to run: their shell has no `LANDED_HISTORY_ENV`, without which it reports… | `packages/agent-factory/src/base/run.ts:35` |
| [`TimeWindow`](base/run-facts.ts.md#interface-TimeWindow) | type | ×3 | ×21 | ISO times; `from` belongs to it, `to` does not. | `packages/agent-factory/src/base/run-facts.ts:137` |
| [`agentConfig`](base/settings.ts.md#interface-agentConfig) | function | ×3 | ×3 | The shipped `agents` with each key the machine file sets replaced; `~/` expanded in every path. | `packages/agent-factory/src/base/settings.ts:145-151` |
| [`assertCheckoutReady`](base/git.ts.md#interface-assertCheckoutReady) | function | ×3 | ×4 | Throws unless `root` is on `branch` with no merge, cherry-pick, revert or rebase in progress. | `packages/agent-factory/src/base/git.ts:404-410` |
| [`conflictMarkerFiles`](base/git.ts.md#interface-conflictMarkerFiles) | function | ×3 | ×4 | The files of `base..head` whose added lines hold a merge's conflict markers, sorted: `git diff --check` reports a… | `packages/agent-factory/src/base/git.ts:489-500` |
| [`copyRepoTemplate`](base/base-test-kit.ts.md#interface-copyRepoTemplate) | function | ×3 | ×3 | Makes `repo` as `build` does, which gets an empty repo with `main` unborn. The process's first call per `key` builds,… | `packages/agent-factory/src/base/base-test-kit.ts:222-236` |
| [`heldTargetCommit`](base/git.ts.md#interface-heldTargetCommit) | function | ×3 | ×3 | The latest commit of the target branch that `head` holds. | `packages/agent-factory/src/base/git.ts:331-333` |
| [`hookTimeoutMs`](base/config.ts.md#interface-hookTimeoutMs) | function | ×3 | ×5 | The limit of one hook run (`after_create`, `after_merge`): 10 min, `FACTORY_HOOK_TIMEOUT_MS` in tests. | `packages/agent-factory/src/base/config.ts:103-105` |
| [`initDraft`](base/draft.ts.md#interface-initDraft) | function | ×3 | ×3 | `source` is the script the gates come from, empty when the template is left as it is. | `packages/agent-factory/src/base/draft.ts:12-19` |
| [`jsonLines`](base/util.ts.md#interface-jsonLines) | re-export | ×3 | ×4 |  | `packages/agent-factory/src/base/util.ts:16` |
| [`linkDependencies`](base/dependency-checkouts.ts.md#interface-linkDependencies) | function | ×3 | ×3 | Makes `&lt;dir>/.deps/` hold exactly a link per dependency to its shared read-only checkout of `plan` (the plan name),… | `packages/agent-factory/src/base/dependency-checkouts.ts:31-40` |
| [`loadDefaults`](base/settings.ts.md#interface-loadDefaults) | function | ×3 | ×3 | The factory's default tiers and roles: every tier and role named. | `packages/agent-factory/src/base/settings.ts:100-110` |
| [`mergePreferringOurs`](base/git.ts.md#interface-mergePreferringOurs) | function | ×3 | ×3 | The tree of `theirs` merged into the commit `ours` from `mergeBase` (as in `mergeTrees`), without a conflict: `ours`'… | `packages/agent-factory/src/base/git.ts:210-213` |
| [`messageMarksDir`](base/home.ts.md#interface-messageMarksDir) | function | ×3 | ×3 | Holds a marker file per session a message arrived for, rewritten at each and watched by the session's notifiers. | `packages/agent-factory/src/base/home.ts:56-58` |
| [`parseFactoryYaml`](base/config.ts.md#interface-parseFactoryYaml) | function | ×3 | ×3 | `factory.yaml` text as `parseFactoryConfig` reads it. Throws an `Error` starting `factory.yaml:`. | `packages/agent-factory/src/base/config.ts:283-285` |
| [`piUsage`](base/util.ts.md#interface-piUsage) | function | ×3 | ×3 | Pi's `usage` of one assistant message, a field it left out counted 0; null without one. | `packages/agent-factory/src/base/util.ts:223-227` |
| [`quantile`](base/util.ts.md#interface-quantile) | function | ×3 | ×6 | The value at `share` (0 to 1) of ascending `sorted`, interpolated linearly at position (n − 1) × share; null for none. | `packages/agent-factory/src/base/util.ts:152-158` |
| [`readCommands`](base/run-facts.ts.md#interface-readCommands) | function | ×3 | ×3 | The recorded commands of wave `wave`, null: of the work outside waves. Empty without a record. | `packages/agent-factory/src/base/run-facts.ts:361-363` |
| [`recordTimeoutsIn`](base/run.ts.md#interface-recordTimeoutsIn) | function | ×3 | ×4 | Where this process records the timeouts that end a step: a task's session (its Pi), a wave's log (its runner). | `packages/agent-factory/src/base/run.ts:107-109` |
| [`removeHome`](base/base-test-kit.ts.md#interface-removeHome) | function | ×3 | ×3 | Stops every process whose command line holds `home` (a unique temporary directory), then removes it. | `packages/agent-factory/src/base/base-test-kit.ts:119-144` |
| [`requireModels`](base/models.ts.md#interface-requireModels) | function | ×3 | ×4 | Refuses (`refused`, one sentence) when the list is empty or a given model is not on it, naming it by its key (a role or… | `packages/agent-factory/src/base/models.ts:59-67` |
| [`restoreEnv`](base/base-test-kit.ts.md#interface-restoreEnv) | function | ×3 | ×3 | Sets the environment back to `saved`: a variable set since is removed. | `packages/agent-factory/src/base/base-test-kit.ts:105-108` |
| [`splitModelId`](base/models.ts.md#interface-splitModelId) | function | ×3 | ×4 | The two halves of a `provider/model` id, split at the first slash (a model's name may hold more); `provider` null… | `packages/agent-factory/src/base/models.ts:17-20` |
| [`stopProcesses`](base/spawn.ts.md#interface-stopProcesses) | function | ×3 | ×3 | Ends the runners `find` lists: SIGTERM, SIGKILL after 10 s, an error after 10 s more. Each pass signals the ones it has… | `packages/agent-factory/src/base/spawn.ts:248-267` |
| [`taskFactoryRoot`](base/release-roots.ts.md#interface-taskFactoryRoot) | function | ×3 | ×4 | The factory root a runner of a task of `wave` starts from: the live wave runner's, else the current release's. | `packages/agent-factory/src/base/release-roots.ts:72-75` |
| [`worktreePath`](base/git.ts.md#interface-worktreePath) | function | ×3 | ×3 | Where a worktree named `name` of `repo` lies when `agent-worktree` does not choose. | `packages/agent-factory/src/base/git.ts:590-592` |
| [`AgentReading`](base/run-facts.ts.md#interface-AgentReading) | type | ×2 | ×2 | What an agent's processes used from the start of this launch of `session` until `at`; a later reading replaces it.… | `packages/agent-factory/src/base/run-facts.ts:53` |
| [`BRAINSTORM_DIFF`](base/card.ts.md#interface-BRAINSTORM_DIFF) | constant | ×2 | ×3 | The type of the session message whose card shows what changed in the session's brainstorm. | `packages/agent-factory/src/base/card.ts:10` |
| [`CHANGELOG_FILE`](base/git.ts.md#interface-CHANGELOG_FILE) | constant | ×2 | ×5 | The changelog a landing writes into its commit. | `packages/agent-factory/src/base/git.ts:25` |
| [`CLI_ENTRY`](base/release-call.ts.md#interface-CLI_ENTRY) | constant | ×2 | ×2 | The entry of the CLI below a factory root. | `packages/agent-factory/src/base/release-call.ts:15` |
| [`CardFinding`](base/card.ts.md#interface-CardFinding) | type | ×2 | ×3 |  | `packages/agent-factory/src/base/card.ts:15` |
| [`CardTask`](base/card.ts.md#interface-CardTask) | type | ×2 | ×3 | A wave's task; `commit` the one it landed, absent when it landed none. | `packages/agent-factory/src/base/card.ts:19` |
| [`CardTone`](base/card.ts.md#interface-CardTone) | type | ×2 | ×5 |  | `packages/agent-factory/src/base/card.ts:13` |
| [`ERROR_TAIL_CHARS`](base/util.ts.md#interface-ERROR_TAIL_CHARS) | constant | ×2 | ×3 | How much of a failed command's output an error message keeps. | `packages/agent-factory/src/base/util.ts:25` |
| [`FactoryErrorDetail`](base/util.ts.md#interface-FactoryErrorDetail) | type | ×2 | ×2 | - `force`: a refused `tasks.remove` that `force: true` would carry out | `packages/agent-factory/src/base/util.ts:39` |
| [`Job`](base/job.ts.md#interface-Job) | interface | ×2 | ×2 |  | `packages/agent-factory/src/base/job.ts:38-42` |
| [`LandedCommit`](base/landed-commits.ts.md#interface-LandedCommit) | interface | ×2 | ×4 |  | `packages/agent-factory/src/base/landed-commits.ts:11-33` |
| [`OrchestratorTurnFact`](base/run-facts.ts.md#interface-OrchestratorTurnFact) | type | ×2 | ×4 | One launched turn of a wave's orchestrator, its changelog entry included. | `packages/agent-factory/src/base/run-facts.ts:78-90` |
| [`PromptPart`](base/run-facts.ts.md#interface-PromptPart) | type | ×2 | ×2 | A part of an agent's first context: what it is and its size. | `packages/agent-factory/src/base/run-facts.ts:35` |
| [`WAVE_TIERS`](base/settings.ts.md#interface-WAVE_TIERS) | constant | ×2 | ×2 | The tiers a role and a wave's task may run on: mini serves only scouts whose caller asks for it and `tasks.start`… | `packages/agent-factory/src/base/settings.ts:24` |
| [`agentValues`](base/agent-values.ts.md#interface-agentValues) | function | ×2 | ×2 | Every current value, for the environment of a child process. | `packages/agent-factory/src/base/agent-values.ts:97-101` |
| [`allEnded`](base/util.ts.md#interface-allEnded) | function | ×2 | ×7 | The results of steps that run at once. A failure is thrown only when all have ended, so no step still writes while the… | `packages/agent-factory/src/base/util.ts:87-90` |
| [`caseDigits`](base/base-test-kit.ts.md#interface-caseDigits) | constant | ×2 | ×4 | `n` as the last group of an id: 12 digits. | `packages/agent-factory/src/base/base-test-kit.ts:69` |
| [`caseSerial`](base/base-test-kit.ts.md#interface-caseSerial) | constant | ×2 | ×7 | The running test's serial, 1 and up; 0 outside a `caseTests` body. | `packages/agent-factory/src/base/base-test-kit.ts:66` |
| [`changedTree`](base/git.ts.md#interface-changedTree) | function | ×2 | ×3 | The tree of `source` (a commit or tree) with `change` made to it in a scratch index: no worktree, index or branch is… | `packages/agent-factory/src/base/git.ts:159-169` |
| [`checked`](base/util.ts.md#interface-checked) | function | ×2 | ×2 | `value` when `validator` accepts it, else `invalid`: `&lt;name>: &lt;field> &lt;why>; ...`, the field a dotted JSON Pointer… | `packages/agent-factory/src/base/util.ts:67-71` |
| [`commitSubjects`](base/git.ts.md#interface-commitSubjects) | function | ×2 | ×2 | The subjects of `base..tip`'s commits on `files` as bullets, at most `SUBJECTS_SHOWN`. | `packages/agent-factory/src/base/git.ts:298-303` |
| [`commitsBehindRelease`](base/release-roots.ts.md#interface-commitsBehindRelease) | function | ×2 | ×2 | The commits of `head` that the release `current` lacks and that touch what the factory in `packageDir` runs on, newest… | `packages/agent-factory/src/base/release-roots.ts:43-52` |
| [`coresUsed`](base/machine-usage.ts.md#interface-coresUsed) | function | ×2 | ×2 | The cores a recorded command used on average, its CPU time over its run time; null when it was not measured. | `packages/agent-factory/src/base/machine-usage.ts:151-155` |
| [`create`](base/store.ts.md#interface-create) | function | ×2 | ×2 | Creates `store` when missing and declares `dirs` in it; idempotent. | `packages/agent-factory/src/base/store.ts:41-43` |
| [`factoryPackageDir`](base/git.ts.md#interface-factoryPackageDir) | function | ×2 | ×5 | The folder of the factory's package in `commit` of `repo`: the nearest package.json up to two folders deep named… | `packages/agent-factory/src/base/git.ts:72-87` |
| [`facts`](base/store.ts.md#interface-facts) | function | ×2 | ×4 | The facts of the memory `path`, newest first; none when it does not exist. | `packages/agent-factory/src/base/store.ts:46-54` |
| [`handLockFile`](base/lock.ts.md#interface-handLockFile) | re-export | ×2 | ×2 |  | `packages/agent-factory/src/base/lock.ts:20` |
| [`jobsOf`](base/job.ts.md#interface-jobsOf) | function | ×2 | ×2 | The jobs Pi session `origin` started; a job whose record is gone or cannot be read is skipped, the latter logged. | `packages/agent-factory/src/base/job.ts:106-114` |
| [`lastSlotDir`](base/session-move.ts.md#interface-lastSlotDir) | constant | ×2 | ×3 | The slot folder the session ran in last, null before its first run. | `packages/agent-factory/src/base/session-move.ts:17` |
| [`linkedCommit`](base/release-roots.ts.md#interface-linkedCommit) | function | ×2 | ×6 | The commit the link `name` (`current`, `previous`) points at, null without one. | `packages/agent-factory/src/base/release-roots.ts:35-37` |
| [`linkedDependencies`](base/dependency-checkouts.ts.md#interface-linkedDependencies) | function | ×2 | ×2 | What `linkDependencies` linked into `&lt;dir>/.deps/`, read back from the links; undefined when it holds none. | `packages/agent-factory/src/base/dependency-checkouts.ts:43-50` |
| [`lockRunner`](base/lock.ts.md#interface-lockRunner) | function | ×2 | ×2 | The runner holding the lock file `path`: its pid when that process runs with `id` among its arguments, else null. | `packages/agent-factory/src/base/lock.ts:23-27` |
| [`logFailedWrite`](base/run-facts.ts.md#interface-logFailedWrite) | function | ×2 | ×2 | Reports that `tool` could not write its `action` line; never throws. | `packages/agent-factory/src/base/run-facts.ts:195-201` |
| [`ls`](base/store.ts.md#interface-ls) | function | ×2 | ×4 | The listing of `dir` (the store's root when omitted): its subdirectories, its memories then documents; null when it… | `packages/agent-factory/src/base/store.ts:57-66` |
| [`messageMark`](base/home.ts.md#interface-messageMark) | constant | ×2 | ×2 | The name of the session's marker in `messageMarksDir`. | `packages/agent-factory/src/base/home.ts:61` |
| [`moveSession`](base/session-move.ts.md#interface-moveSession) | function | ×2 | ×2 | Points the session's folder at `slotDir`. Its file (null before its first run) is rewritten, atomically, only where it… | `packages/agent-factory/src/base/session-move.ts:32-43` |
| [`patchSections`](base/git.ts.md#interface-patchSections) | function | ×2 | ×4 | The file sections of a `git diff` patch with the path each names (`diff --git a/&lt;path> b/&lt;path>`), in order. | `packages/agent-factory/src/base/git.ts:463-470` |
| [`pathsMatching`](base/config.ts.md#interface-pathsMatching) | function | ×2 | ×2 | The paths of `paths` that one of `globs` matches. | `packages/agent-factory/src/base/config.ts:340-343` |
| [`protectedPaths`](base/config.ts.md#interface-protectedPaths) | function | ×2 | ×2 | The paths of `paths` that a protected glob matches, and every rendered map file whatever the globs. | `packages/agent-factory/src/base/config.ts:346-349` |
| [`rateLimitError`](base/pi-events.ts.md#interface-rateLimitError) | function | ×2 | ×2 | The provider's rate-limit error that ended the run, null when it did not end on one. | `packages/agent-factory/src/base/pi-events.ts:23-26` |
| [`readRecentCommands`](base/run-facts.ts.md#interface-readRecentCommands) | function | ×2 | ×2 | The commands of all scopes that ended since `sinceMs`, read only from the ends of the files written since then. | `packages/agent-factory/src/base/run-facts.ts:353-358` |
| [`readingsByLaunch`](base/run-facts.ts.md#interface-readingsByLaunch) | function | ×2 | ×2 | Each launch's readings, oldest first: a reading belongs to the latest launch of its session at or before it. | `packages/agent-factory/src/base/run-facts.ts:224-229` |
| [`rebaseInProgress`](base/git.ts.md#interface-rebaseInProgress) | function | ×2 | ×4 | The conflicting (unmerged) files of a rebase in progress in `root`, or null when no rebase is in progress. | `packages/agent-factory/src/base/git.ts:413-417` |
| [`releasesDir`](base/home.ts.md#interface-releasesDir) | function | ×2 | ×14 | The factory's releases (`src/release.ts`): its link `current` names the commit every runner and Pi's plugin run. | `packages/agent-factory/src/base/home.ts:41-43` |
| [`reportIgnoredKeysTo`](base/config.ts.md#interface-reportIgnoredKeysTo) | function | ×2 | ×3 | Where this process tells which keys of `factory.yaml` it ignores, once per set of keys; null, as at its start: it… | `packages/agent-factory/src/base/config.ts:293-296` |
| [`requiredAgentValue`](base/agent-values.ts.md#interface-requiredAgentValue) | function | ×2 | ×10 | The value `name`; refused when the calling agent has none. | `packages/agent-factory/src/base/agent-values.ts:85-89` |
| [`roleModel`](base/settings.ts.md#interface-roleModel) | function | ×2 | ×3 | The model `role` runs on: the model of its `roleTier`. | `packages/agent-factory/src/base/settings.ts:261-263` |
| [`runAfterCreate`](base/config.ts.md#interface-runAfterCreate) | function | ×2 | ×2 | Runs `hooks` (default: `hooks.after_create` of the worktree's `factory.yaml`) in `worktree`; throws on the first that… | `packages/agent-factory/src/base/config.ts:108-116` |
| [`runCallOutsideView`](base/read-only-view.ts.md#interface-runCallOutsideView) | function | ×2 | ×2 | Called by an entry before it does its work: in a read-only view, runs this process's own command line again outside and… | `packages/agent-factory/src/base/read-only-view.ts:185-214` |
| [`sessionFolder`](base/session-move.ts.md#interface-sessionFolder) | constant | ×2 | ×3 | The folder the session works in: its header's cwd. | `packages/agent-factory/src/base/session-move.ts:14` |
| [`settingsSchema`](base/settings.ts.md#interface-settingsSchema) | function | ×2 | ×2 | The settings `scope` takes, each optional, no other key: an action's param and the check of committed settings. | `packages/agent-factory/src/base/settings.ts:81-83` |
| [`shellWord`](base/util.ts.md#interface-shellWord) | function | ×2 | ×2 | `word` as one word of a shell command, quoted where the shell would read it otherwise. | `packages/agent-factory/src/base/util.ts:248-250` |
| [`splitTitle`](base/util.ts.md#interface-splitTitle) | function | ×2 | ×4 | A title split at its conventional prefix; no prefix leaves `prefix` empty. | `packages/agent-factory/src/base/util.ts:179-182` |
| [`stackBase`](base/git.ts.md#interface-stackBase) | function | ×2 | ×2 | The stack commit the task's own change sits on (`stackInHistory`): it holds predecessors' changes that are not the… | `packages/agent-factory/src/base/git.ts:355-360` |
| [`stackInHistory`](base/git.ts.md#interface-stackInHistory) | function | ×2 | ×3 | The stack commit the task started on (`baseSha`) while it is in HEAD's history and not on the target, also after the… | `packages/agent-factory/src/base/git.ts:339-349` |
| [`startRunner`](base/lock.ts.md#interface-startRunner) | function | ×2 | ×3 | Starts `bun &lt;argv>` detached in `cwd` (`spawnDetached`), output appended to `log`, with the `runnerEnv` of `env` plus… | `packages/agent-factory/src/base/lock.ts:45-60` |
| [`stopJob`](base/job.ts.md#interface-stopJob) | function | ×2 | ×2 |  | `packages/agent-factory/src/base/job.ts:116-122` |
| [`targetMoved`](base/git.ts.md#interface-targetMoved) | function | ×2 | ×3 | Whether the target branch holds commits the task branch does not build on yet. | `packages/agent-factory/src/base/git.ts:391-393` |
| [`taskCoderTier`](base/settings.ts.md#interface-taskCoderTier) | function | ×2 | ×2 | DECISION GATE: Coder tier of a `tasks.start` task: factory, the supervisor's tier when its role's TASK_TIERS has it,… | `packages/agent-factory/src/base/settings.ts:272-277` |
| [`threadRecordIn`](base/thread-record.ts.md#interface-threadRecordIn) | constant | ×2 | ×2 |  | `packages/agent-factory/src/base/thread-record.ts:11` |
| [`toCents`](base/util.ts.md#interface-toCents) | function | ×2 | ×5 | A cost in dollars as whole cents, the unit of `FactoryCard.cost`; undefined while unknown. | `packages/agent-factory/src/base/util.ts:147-149` |
| [`withoutPaths`](base/util.ts.md#interface-withoutPaths) | function | ×2 | ×2 | Every absolute path in free text as `&lt;path>` (one rule for the agent view and a wave's stage details). | `packages/agent-factory/src/base/util.ts:253-255` |
| [`worktreeChangedPaths`](base/git.ts.md#interface-worktreeChangedPaths) | function | ×2 | ×2 | The paths that differ between `base` and the working tree of `root` (`snapshotTree`: untracked files included). | `packages/agent-factory/src/base/git.ts:478-480` |
| [`AGENTS_SLICE`](base/control-group.ts.md#interface-AGENTS_SLICE) | constant | ×1 | ×1 | Holds every runner `spawn.ts` starts, with the agents in them. | `packages/agent-factory/src/base/control-group.ts:17` |
| [`AGENT_VALUE_NAMES`](base/agent-values.ts.md#interface-AGENT_VALUE_NAMES) | constant | ×1 | ×1 | Every variable name an agent's tools or hooks read as an agent value. | `packages/agent-factory/src/base/agent-values.ts:54` |
| [`ALLOWED_GIT_TEXT`](base/git-rules.ts.md#interface-ALLOWED_GIT_TEXT) | constant | ×1 | ×1 |  | `packages/agent-factory/src/base/git-rules.ts:37` |
| [`AppSlots`](base/config.ts.md#interface-AppSlots) | interface | ×1 | ×2 | `command`: the pool's argv, its action and options appended; `apps`: each app's name and description. | `packages/agent-factory/src/base/config.ts:86-89` |
| [`AskParams`](base/decision-ask.ts.md#interface-AskParams) | type | ×1 | ×1 | What an agent asks: `question` and, for a structured ask, the fields of `DECISION_ASK_PARAMS`. | `packages/agent-factory/src/base/decision-ask.ts:28` |
| [`CardKind`](base/card.ts.md#interface-CardKind) | type | ×1 | ×2 |  | `packages/agent-factory/src/base/card.ts:12` |
| [`CardSection`](base/card.ts.md#interface-CardSection) | type | ×1 | ×4 | One section of a plan's summary; `items` is never empty. | `packages/agent-factory/src/base/card.ts:34` |
| [`CardSpecification`](base/card.ts.md#interface-CardSpecification) | type | ×1 | ×1 | One specification of a landed plan; `cost` in DOLLARS, unlike `FactoryCard.cost`. | `packages/agent-factory/src/base/card.ts:21-32` |
| [`CommandOptions`](base/run.ts.md#interface-CommandOptions) | interface | ×1 | ×1 |  | `packages/agent-factory/src/base/run.ts:73-86` |
| [`DECISION_ASK_PARAMS`](base/decision-ask.ts.md#interface-DECISION_ASK_PARAMS) | constant | ×1 | ×1 | The fields that make an ask structured, beside its `question`. | `packages/agent-factory/src/base/decision-ask.ts:11-25` |
| [`FACTORY_ERROR_CODES`](base/util.ts.md#interface-FACTORY_ERROR_CODES) | constant | ×1 | ×1 |  | `packages/agent-factory/src/base/util.ts:27` |
| [`FakePiEngine`](base/base-test-kit.ts.md#interface-FakePiEngine) | type | ×1 | ×2 | A Pi engine on harness-bridge's fake native Pi, its agent and state dirs under a test's own dir. | `packages/agent-factory/src/base/base-test-kit.ts:250-257` |
| [`KEYS`](base/config.ts.md#interface-KEYS) | constant | ×1 | ×1 | Every top-level key of `factory.yaml`, once: its schema and its default, which also stands for `null`. Any other key is… | `packages/agent-factory/src/base/config.ts:135-215` |
| [`LOCKFILES`](base/git.ts.md#interface-LOCKFILES) | constant | ×1 | ×1 | Lockfiles: their bodies are noise in a review and go last in a patch. A change to one makes a merge run… | `packages/agent-factory/src/base/git.ts:31` |
| [`MeasuredOptions`](base/machine-usage.ts.md#interface-MeasuredOptions) | type | ×1 | ×1 |  | `packages/agent-factory/src/base/machine-usage.ts:32-47` |
| [`MeasuredResult`](base/machine-usage.ts.md#interface-MeasuredResult) | type | ×1 | ×1 |  | `packages/agent-factory/src/base/machine-usage.ts:53` |
| [`PlanSpecInputs`](base/run-facts.ts.md#interface-PlanSpecInputs) | type | ×1 | ×2 |  | `packages/agent-factory/src/base/run-facts.ts:108-112` |
| [`RATE_LIMIT_PATTERN`](base/pi-events.ts.md#interface-RATE_LIMIT_PATTERN) | constant | ×1 | ×1 |  | `packages/agent-factory/src/base/pi-events.ts:11` |
| [`RELEASE_NAME`](base/release-roots.ts.md#interface-RELEASE_NAME) | constant | ×1 | ×1 | The folder name of a release: its full commit. | `packages/agent-factory/src/base/release-roots.ts:23` |
| [`RUN`](base/base-test-kit.ts.md#interface-RUN) | constant | ×1 | ×4 | Part of every fixed id and session id of the tests: a concurrent test run (another worktree) never matches these… | `packages/agent-factory/src/base/base-test-kit.ts:184` |
| [`RecordedCommand`](base/machine-usage.ts.md#interface-RecordedCommand) | type | ×1 | ×2 |  | `packages/agent-factory/src/base/machine-usage.ts:49` |
| [`ReviewPreview`](base/config.ts.md#interface-ReviewPreview) | interface | ×1 | ×4 |  | `packages/agent-factory/src/base/config.ts:91-96` |
| [`SETTINGS`](base/settings.ts.md#interface-SETTINGS) | constant | ×1 | ×1 | Every setting, once: its schema, its default (none: resolved elsewhere), the scopes that take it, its fields in the… | `packages/agent-factory/src/base/settings.ts:38-74` |
| [`SLOT_HELD_ENV`](base/run.ts.md#interface-SLOT_HELD_ENV) | constant | ×1 | ×2 |  | `packages/agent-factory/src/base/run.ts:41` |
| [`SpanKind`](base/run-facts.ts.md#interface-SpanKind) | type | ×1 | ×1 | agent: launch to exit; slot_wait: before a launch; review_wait: a round before its reviewer; answer_wait: on a… | `packages/agent-factory/src/base/run-facts.ts:29` |
| [`StoreSeed`](base/store-test-kit.ts.md#interface-StoreSeed) | type | ×1 | ×1 |  | `packages/agent-factory/src/base/store-test-kit.ts:14` |
| [`TASK_RUNNER_ENTRY`](base/release-roots.ts.md#interface-TASK_RUNNER_ENTRY) | constant | ×1 | ×1 | The entry of a task's runner below its factory root. | `packages/agent-factory/src/base/release-roots.ts:81` |
| [`TASK_TIERS`](base/settings.ts.md#interface-TASK_TIERS) | constant | ×1 | ×1 | The tiers a `tasks.start` task may name, by its role. | `packages/agent-factory/src/base/settings.ts:26` |
| [`TEST_JOBS_ENV`](base/run.ts.md#interface-TEST_JOBS_ENV) | constant | ×1 | ×1 | Set in a booked command (`pool/core-budget.ts`): the cores it may use, and that what it runs books none of its own. | `packages/agent-factory/src/base/run.ts:40` |
| [`TaskFiles`](base/config.ts.md#interface-TaskFiles) | interface | ×1 | ×3 |  | `packages/agent-factory/src/base/config.ts:356-360` |
| [`TaskGit`](base/git.ts.md#interface-TaskGit) | type | ×1 | ×1 |  | `packages/agent-factory/src/base/git.ts:220` |
| [`TokenPrices`](base/run-facts.ts.md#interface-TokenPrices) | type | ×1 | ×1 |  | `packages/agent-factory/src/base/run-facts.ts:36` |
| [`WAVE_RUNNER_ENTRY`](base/release-roots.ts.md#interface-WAVE_RUNNER_ENTRY) | constant | ×1 | ×1 | The entry of a wave's runner below its factory root. | `packages/agent-factory/src/base/release-roots.ts:78` |
| [`addAllArgs`](base/git.ts.md#interface-addAllArgs) | function | ×1 | ×1 | `git add -A` arguments that leave out untracked nested repositories: one without a commit makes `add` fail, one with a… | `packages/agent-factory/src/base/git.ts:232-235` |
| [`agentConfigPath`](base/settings.ts.md#interface-agentConfigPath) | function | ×1 | ×2 |  | `packages/agent-factory/src/base/settings.ts:140-142` |
| [`apply`](base/store.ts.md#interface-apply) | function | ×1 | ×1 | Applies `ops` to `store`; ops that succeed stay applied when others fail. | `packages/agent-factory/src/base/store.ts:33-38` |
| [`browserScope`](base/spawn.ts.md#interface-browserScope) | function | ×1 | ×1 | The command line that runs `command`, which may start a browser, in a scope of its own in `BROWSER_SLICE`; the command… | `packages/agent-factory/src/base/spawn.ts:120-130` |
| [`callCli`](base/release-call.ts.md#interface-callCli) | function | ×1 | ×1 | Runs one core action in the CLI at `root` (`--call`: no role check, no view); throws the core's `FactoryError`. | `packages/agent-factory/src/base/release-call.ts:57-61` |
| [`caseTests`](base/base-test-kit.ts.md#interface-caseTests) | function | ×1 | ×2 | A `test` whose body (after `setup`, when given) runs in a scope of its own. | `packages/agent-factory/src/base/base-test-kit.ts:72-83` |
| [`changeId`](base/git.ts.md#interface-changeId) | function | ×1 | ×1 | The patch id of `tree` against `base` (`git patch-id --stable`): the same for the same change whatever `base` is, so a… | `packages/agent-factory/src/base/git.ts:506-511` |
| [`coderModels`](base/settings.ts.md#interface-coderModels) | function | ×1 | ×2 | The coder models of a wave's `specs`, by task; a task's tier the coder has not is refused. | `packages/agent-factory/src/base/settings.ts:267-269` |
| [`commandName`](base/machine-usage.ts.md#interface-commandName) | function | ×1 | ×1 | The name a command without a `command` of its own is recorded under: its first words. Those after every leading `env… | `packages/agent-factory/src/base/machine-usage.ts:144-148` |
| [`commitSettings`](base/base-test-kit.ts.md#interface-commitSettings) | function | ×1 | ×1 | Commits `settings` as the whole `settings` section of `factory.yaml` on `repo`'s checked-out `main`, where the factory… | `packages/agent-factory/src/base/base-test-kit.ts:239-247` |
| [`commitTitlesIfPresent`](base/git.ts.md#interface-commitTitlesIfPresent) | function | ×1 | ×1 | The short hash and subject line of each of `commits` (full hashes) still in the repository, by full hash: at most one… | `packages/agent-factory/src/base/git.ts:551-559` |
| [`committedFindingCategories`](base/config.ts.md#interface-committedFindingCategories) | function | ×1 | ×1 | The `categories_findings` of the committed `factory.yaml` (`committedConfig`); undefined when not set. | `packages/agent-factory/src/base/config.ts:407-409` |
| [`committedSettings`](base/config.ts.md#interface-committedSettings) | function | ×1 | ×1 | The `settings` section of the committed `factory.yaml` (`committedConfig`); `{}` without the file or the section. | `packages/agent-factory/src/base/config.ts:398-404` |
| [`decisionAsk`](base/decision-ask.ts.md#interface-decisionAsk) | function | ×1 | ×1 | The structured ask in `params`, or null for a free-text ask; throws naming the first broken rule. | `packages/agent-factory/src/base/decision-ask.ts:31-48` |
| [`diffFileCounts`](base/git.ts.md#interface-diffFileCounts) | function | ×1 | ×2 | Added and removed lines per changed path of `tree` against `base`, no renames. | `packages/agent-factory/src/base/git.ts:521-527` |
| [`diffFileCountsIfPresent`](base/git.ts.md#interface-diffFileCountsIfPresent) | function | ×1 | ×2 | `diffFileCounts`, or null when the repository, `base` or `tree` is gone. | `packages/agent-factory/src/base/git.ts:545-548` |
| [`diffPaths`](base/git.ts.md#interface-diffPaths) | function | ×1 | ×1 | The paths that differ between `base` and `tree`, in git's (byte-sorted) order. A rename lists both of its paths. | `packages/agent-factory/src/base/git.ts:473-475` |
| [`errorLine`](base/util.ts.md#interface-errorLine) | function | ×1 | ×1 | The line of a failed command's output that states its error (of several the first: a cause follows its error), else its… | `packages/agent-factory/src/base/util.ts:140-144` |
| [`factoryExtensions`](base/settings.ts.md#interface-factoryExtensions) | function | ×1 | ×1 | Pi's `-e` sources of every agent's Pi: the configured extensions in load order, an `npm:` one as its installed… | `packages/agent-factory/src/base/settings.ts:219-221` |
| [`factoryGit`](base/base-test-kit.ts.md#interface-factoryGit) | function | ×1 | ×1 | `git` as the factory runs it: a landed branch counts as merged (`LANDED_HISTORY_ENV`), where `git` sees the clean… | `packages/agent-factory/src/base/base-test-kit.ts:100-102` |
| [`fakePiEngine`](base/base-test-kit.ts.md#interface-fakePiEngine) | function | ×1 | ×1 |  | `packages/agent-factory/src/base/base-test-kit.ts:259-269` |
| [`gitRefusal`](base/git-rules.ts.md#interface-gitRefusal) | function | ×1 | ×1 | Why `git &lt;args>` is refused, or null when it is a read-only command. | `packages/agent-factory/src/base/git-rules.ts:48-59` |
| [`handleTask`](base/run-facts.ts.md#interface-handleTask) | function | ×1 | ×1 | The task a coder's or documenter's handle (`&lt;role>:&lt;task id>`) names; null for any other agent. | `packages/agent-factory/src/base/run-facts.ts:211-213` |
| [`holdFactoryCpuWeight`](base/spawn.ts.md#interface-holdFactoryCpuWeight) | function | ×1 | ×1 | Makes `factory.slice` carry `RUNNER_CPU_WEIGHT` until logout; call it before placing a unit in one of its slices. | `packages/agent-factory/src/base/spawn.ts:88-91` |
| [`holdsFile`](base/git.ts.md#interface-holdsFile) | function | ×1 | ×3 | Whether `source` (a commit or tree) holds the file `path`. | `packages/agent-factory/src/base/git.ts:216-218` |
| [`isScoutPi`](base/agent-values.ts.md#interface-isScoutPi) | function | ×1 | ×1 | Whether this pi runs a scout: a scout starts no scout. | `packages/agent-factory/src/base/agent-values.ts:92-94` |
| [`leaveSlot`](base/session-move.ts.md#interface-leaveSlot) | constant | ×1 | ×1 | Leaves the session's folder pointing nowhere: what still runs in it fails instead of reaching the slot's next holder. | `packages/agent-factory/src/base/session-move.ts:26` |
| [`linkTarget`](base/release-roots.ts.md#interface-linkTarget) | constant | ×1 | ×3 | What the link `name` (`current`, `previous`) points at, relative to the releases folder: `&lt;commit>` or… | `packages/agent-factory/src/base/release-roots.ts:32` |
| [`loadModels`](base/models.ts.md#interface-loadModels) | function | ×1 | ×2 | A missing or empty file is `[]`. An invalid file throws an `Error` naming the file. | `packages/agent-factory/src/base/models.ts:39-48` |
| [`localBranches`](base/git.ts.md#interface-localBranches) | function | ×1 | ×1 | The names of the repository's local branches. | `packages/agent-factory/src/base/git.ts:45-48` |
| [`machineFactsDir`](base/run-facts.ts.md#interface-machineFactsDir) | constant | ×1 | ×2 |  | `packages/agent-factory/src/base/run-facts.ts:161` |
| [`machineName`](base/run-facts.ts.md#interface-machineName) | function | ×1 | ×1 | The name of this machine on every fact it writes. | `packages/agent-factory/src/base/run-facts.ts:170-172` |
| [`markReleaseUse`](base/release-users.ts.md#interface-markReleaseUse) | function | ×1 | ×1 | Marks the release holding `codeDir` as used by this process; code outside the releases marks nothing. | `packages/agent-factory/src/base/release-users.ts:22-29` |
| [`mergeWithMarkers`](base/git.ts.md#interface-mergeWithMarkers) | function | ×1 | ×3 | A commit on `ours`, its only parent, of `theirs` merged in with the conflict markers left, and the conflicting files. A… | `packages/agent-factory/src/base/git.ts:194-199` |
| [`mergedTreeWithConfigOf`](base/git.ts.md#interface-mergedTreeWithConfigOf) | function | ×1 | ×2 | The tree to commit of a merge with conflicts (`mergeTrees`): `factory.yaml`, when it conflicts, whole as `side` (a… | `packages/agent-factory/src/base/git.ts:185-188` |
| [`modelsCommand`](base/models.ts.md#interface-modelsCommand) | function | ×1 | ×1 | `/factory models [add &lt;id> \| remove &lt;id> \| set &lt;id> ...]`; no args lists them. Reports through `ctx.ui.notify`. | `packages/agent-factory/src/base/models.ts:92-125` |
| [`noted`](base/base-test-kit.ts.md#interface-noted) | function | ×1 | ×3 | What the played agents and stand-in runners of this test noted of `kind` (`$FACTORY_FAKE_PI_LOG`), oldest first. | `packages/agent-factory/src/base/base-test-kit.ts:187-194` |
| [`planJobRecords`](base/job.ts.md#interface-planJobRecords) | function | ×1 | ×1 | The records of a plan agent's jobs in `&lt;factory home>/&lt;folder>/`: per job id a directory, the id URI-encoded, with… | `packages/agent-factory/src/base/job.ts:48-67` |
| [`rangedReadInput`](base/util.ts.md#interface-rangedReadInput) | function | ×1 | ×1 | The input of a `read` without a range, ranged from the file start; null for any other call. A range is the only read… | `packages/agent-factory/src/base/util.ts:125-128` |
| [`readFactoryYaml`](base/config.ts.md#interface-readFactoryYaml) | function | ×1 | ×1 | Committed `factory.yaml` text as `readFactoryConfig` reads it. Throws an `Error` starting `factory.yaml:`. | `packages/agent-factory/src/base/config.ts:335-337` |
| [`releasedDirs`](base/git.ts.md#interface-releasedDirs) | function | ×1 | ×1 | The folders the factory in `packageDir` runs on, as `commit` declares them: its own and those of its `workspace:*`… | `packages/agent-factory/src/base/git.ts:114-129` |
| [`removePlanCheckouts`](base/dependency-checkouts.ts.md#interface-removePlanCheckouts) | function | ×1 | ×1 | Removes every shared checkout of `plan` (git worktree remove in its repository, then the folder). | `packages/agent-factory/src/base/dependency-checkouts.ts:53-64` |
| [`removeReleaseMarks`](base/release-users.ts.md#interface-removeReleaseMarks) | function | ×1 | ×1 | Removes the marks folder of a release that is being deleted. | `packages/agent-factory/src/base/release-users.ts:54-56` |
| [`removeUntracked`](base/git.ts.md#interface-removeUntracked) | function | ×1 | ×1 | Deletes the untracked files of `root` that are not ignored. Never `-x`: ignored files (caches, deps) stay. | `packages/agent-factory/src/base/git.ts:428-430` |
| [`runCliChild`](base/release-call.ts.md#interface-runCliChild) | function | ×1 | ×2 | Runs `&lt;action> - &lt;mode>` of the CLI at `root` with `params` on stdin and answers the JSON object it prints; a CLI that… | `packages/agent-factory/src/base/release-call.ts:29-52` |
| [`runMeasured`](base/machine-usage.ts.md#interface-runMeasured) | function | ×1 | ×1 |  | `packages/agent-factory/src/base/machine-usage.ts:81-121` |
| [`runnerEnv`](base/run.ts.md#interface-runnerEnv) | function | ×1 | ×1 | The environment of a detached runner: what `handedOnEnvironment` lets through of the `inheritableEnv` of `env`, without… | `packages/agent-factory/src/base/run.ts:63-66` |
| [`saveModels`](base/models.ts.md#interface-saveModels) | function | ×1 | ×1 | Checks each id (`provider/model`, else `invalid`), drops repeats (first one kept), writes atomically. | `packages/agent-factory/src/base/models.ts:51-53` |
| [`sharedCommit`](base/git.ts.md#interface-sharedCommit) | function | ×1 | ×2 | The latest commit both hold; null when their histories share none, as after a rewrite of one. | `packages/agent-factory/src/base/git.ts:313-320` |
| [`spawnDetached`](base/spawn.ts.md#interface-spawnDetached) | function | ×1 | ×1 | Starts `command` (through `runnerSpawn`) detached in `cwd` with `env`, output appended to `logPath`. Resolves with its… | `packages/agent-factory/src/base/spawn.ts:212-228` |
| [`sweepReleaseUsers`](base/release-users.ts.md#interface-sweepReleaseUsers) | function | ×1 | ×1 | The releases a living process marked, after deleting every mark of a dead one. | `packages/agent-factory/src/base/release-users.ts:45-51` |
| [`targetMergeBase`](base/git.ts.md#interface-targetMergeBase) | function | ×1 | ×1 | What `head` and its target are merged from, a commit or a tree: their merge base, with the changes of a stack commit in… | `packages/agent-factory/src/base/git.ts:367-373` |
| [`taskGit`](base/git.ts.md#interface-taskGit) | function | ×1 | ×1 | The task's git identity. Throws when `cwd` is not the root of a linked git worktree on a branch with at least one… | `packages/agent-factory/src/base/git.ts:284-295` |
| [`timeoutText`](base/run.ts.md#interface-timeoutText) | function | ×1 | ×1 |  | `packages/agent-factory/src/base/run.ts:111-113` |
| [`toolFailureLog`](base/run-facts.ts.md#interface-toolFailureLog) | function | ×1 | ×1 | The tool failures of the plan store `store`, or with null of the factory home. | `packages/agent-factory/src/base/run-facts.ts:184-186` |
| [`usageBetween`](base/control-group.ts.md#interface-usageBetween) | function | ×1 | ×1 | What one group used between two readings of it. | `packages/agent-factory/src/base/control-group.ts:104-112` |
| [`utcDay`](base/run-facts.ts.md#interface-utcDay) | constant | ×1 | ×1 |  | `packages/agent-factory/src/base/run-facts.ts:167` |
| [`viewEngine`](base/engine.ts.md#interface-viewEngine) | function | ×1 | ×1 | The engine for a view, which neither logs, waits for a service nor retries a configured one that just failed. | `packages/agent-factory/src/base/engine.ts:71-75` |
| [`writeStore`](base/store-test-kit.ts.md#interface-writeStore) | function | ×1 | ×1 |  | `packages/agent-factory/src/base/store-test-kit.ts:52-64` |

**`FactoryError`** · `packages/agent-factory/src/base/util.ts:42-51` · class · ×112 files · ×391 uses

```ts
export class FactoryError extends Error
```

One sentence with a code, one of `FACTORY_ERROR_CODES`.

**`errorText`** · `packages/agent-factory/src/base/util.ts:79-81` · function · ×94 files · ×231 uses

```ts
export function errorText(error: unknown): string
```

**`runCommand`** · `packages/agent-factory/src/base/run.ts:207` · constant · ×59 files · ×303 uses

```ts
export const runCommand: Exec
```

Runs one command in its own process group, nothing can cancel it. For callers that need no `CommandRunner`.

**`git`** · `packages/agent-factory/src/base/git.ts:34-42` · function · ×49 files · ×202 uses

```ts
export async function git(exec: Exec, cwd: string, args: string[], env?: Record<string, string>): Promise<string>
```

Stdout of `git <args>` in `cwd`, trimmed. Throws with the end of the output when git fails, with the exit code when it printed nothing.

**`short`** · `packages/agent-factory/src/base/util.ts:185-187` · function · ×48 files · ×207 uses

```ts
export function short(id: string | null | undefined): string
```

An id as the views show it: its first 8 characters.

**`factoryHome`** · `packages/agent-factory/src/base/home.ts:21-24` · function · ×39 files · ×45 uses

```ts
export function factoryHome(): string
```

The folder of the factory's machine state, its links followed: a session harness-bridge launched has an agent dir of
its own whose `factory` links to the user's, and below that long path a socket exceeds the unix limit.

**`RunnerEnv`** · `packages/agent-factory/src/base/spawn.ts:23` · type · ×36 files · ×106 uses

```ts
export type RunnerEnv
```

The environment of the runners a caller starts (`process.env` when it gives none).

**`ifMissing`** · `packages/agent-factory/src/base/util.ts:16` · re-export · ×36 files · ×69 uses

**`writeAtomic`** · `packages/agent-factory/src/base/util.ts:16` · re-export · ×33 files · ×43 uses

**`AGENT_VALUE`** · `packages/agent-factory/src/base/agent-values.ts:14-49` · constant · ×29 files · ×111 uses

```ts
export const AGENT_VALUE
```

**`oneLine`** · `packages/agent-factory/src/base/util.ts:167-169` · function · ×24 files · ×47 uses

```ts
export function oneLine(text: string): string
```

One line: each newline with the whitespace around it becomes one space (git output in an error).

**`card`** · `packages/agent-factory/src/base/card.ts:82-87` · function · ×21 files · ×77 uses

```ts
export function card(kind: CardKind, tone: CardTone, title: string, draft: Draft = {}): FactoryCard
```

The card with no undefined field, no empty list and no empty text, inside its specifications too.

**`Exec`** · `packages/agent-factory/src/base/run.ts:102` · type · ×19 files · ×57 uses

```ts
export type Exec
```

**`isRecord`** · `packages/agent-factory/src/base/util.ts:109-111` · function · ×18 files · ×45 uses

```ts
export function isRecord(value: unknown): value is Record<string, unknown>
```

**`withLock`** · `packages/agent-factory/src/base/lock.ts:20` · re-export · ×18 files · ×22 uses

**`isAncestor`** · `packages/agent-factory/src/base/git.ts:306-310` · function · ×17 files · ×34 uses

```ts
export async function isAncestor(exec: Exec, root: string, ancestor: string, commit: string): Promise<boolean>
```

Whether `ancestor` is an ancestor of (or is) `commit`. Throws when git fails otherwise.

**`unlessRemoved`** · `packages/agent-factory/src/base/util.ts:54-61` · function · ×16 files · ×19 uses

```ts
export async function unlessRemoved<T>(read: Promise<T>): Promise<T | null>
```

What `read` answers, null when what it names was removed.

**`FactoryCard`** · `packages/agent-factory/src/base/card.ts:37-72` · interface · ×15 files · ×65 uses

```ts
export interface FactoryCard
```

Version 1 (contract `cards`). A renderer ignores fields it does not know.

**`RunFacts`** · `packages/agent-factory/src/base/run-facts.ts:117-134` · type · ×15 files · ×28 uses

```ts
export type RunFacts
```

**`plural`** · `packages/agent-factory/src/base/util.ts:171-173` · function · ×15 files · ×61 uses

```ts
export function plural(count: number, word: string): string
```

**`nonEmpty`** · `packages/agent-factory/src/base/util.ts:241-243` · function · ×14 files · ×23 uses

```ts
export function nonEmpty(value: unknown): string | undefined
```

**`recordRunFact`** · `packages/agent-factory/src/base/run-facts.ts:279-285` · function · ×14 files · ×17 uses

```ts
export async function recordRunFact(input: RunFactInput): Promise<void>
```

Appends one fact; never throws: a failed write is a tool failure of the factory and the caller goes on.

**`isBusy`** · `packages/agent-factory/src/base/util.ts:16` · re-export · ×13 files · ×16 uses

**`loadTaskFiles`** · `packages/agent-factory/src/base/config.ts:365-375` · function · ×13 files · ×20 uses

```ts
export async function loadTaskFiles(exec: Exec, root: string, base: string): Promise<TaskFiles>
```

`factory.yaml` and the role prompts of commit `base` in the repository of `root`. Throws on a `factory.yaml` that does not parse.

**`primaryCheckout`** · `packages/agent-factory/src/base/git.ts:223-226` · function · ×13 files · ×20 uses

```ts
export async function primaryCheckout(exec: Exec, cwd: string): Promise<{ primary: string; gitDir: string }>
```

Primary checkout of the repository `cwd` belongs to, and its git directory (where the merge lock lives).

**`unlockFile`** · `packages/agent-factory/src/base/lock.ts:20` · re-export · ×13 files · ×22 uses

**`lockHeld`** · `packages/agent-factory/src/base/lock.ts:20` · re-export · ×12 files · ×15 uses

**`FactoryConfig`** · `packages/agent-factory/src/base/config.ts:35-83` · interface · ×11 files · ×26 uses

```ts
export interface FactoryConfig
```

**`outputTail`** · `packages/agent-factory/src/base/util.ts:131-133` · function · ×11 files · ×17 uses

```ts
export function outputTail(output: string, chars: number = ERROR_TAIL_CHARS): string
```

The trimmed end of a command's output, `"killed"` when it printed nothing.

**`resolveSettings`** · `packages/agent-factory/src/base/settings.ts:237-248` · function · ×11 files · ×13 uses

```ts
export function resolveSettings(layers: readonly StoredSettings[]): ResolvedSettings
```

Each key: the last layer that sets it, else the table's default. `models` and `roles`
merge per name over `defaults.yaml`.

**`memoryStoreRoot`** · `packages/agent-factory/src/base/store.ts:19-21` · function · ×10 files · ×14 uses

```ts
export function memoryStoreRoot(): string
```

Where memory-store keeps its stores: `MEMORY_STORE_ROOT`, else `~/.pi/memory_store`.

**`nulList`** · `packages/agent-factory/src/base/git.ts:61-63` · function · ×10 files · ×13 uses

```ts
export function nulList(text: string): string[]
```

**`dollars`** · `packages/agent-factory/src/base/util.ts:195-197` · function · ×9 files · ×47 uses

```ts
export function dollars(cost: number | null): string
```

`$2.10`; `?` for an unknown cost.

**`ownFactoryRoot`** · `packages/agent-factory/src/base/release-roots.ts:55` · constant · ×9 files · ×13 uses

```ts
export const ownFactoryRoot: string
```

The factory root of the running code.

**`readJsonl`** · `packages/agent-factory/src/base/util.ts:200-202` · function · ×9 files · ×12 uses

```ts
export async function readJsonl<T = Record<string, unknown>>(path: string): Promise<T[]>
```

`jsonLines` of the file `path`; none when it does not exist.

**`JobKind`** · `packages/agent-factory/src/base/job.ts:21-36` · interface · ×8 files · ×8 uses

```ts
export interface JobKind<JobRecord>
```

A kind of detached job; its own module (proofs, land hooks, scouts, architect) owns its paths and its record.

**`NO_USAGE`** · `packages/agent-factory/src/base/util.ts:204` · constant · ×8 files · ×11 uses

```ts
export const NO_USAGE: Usage
```

**`addUsage`** · `packages/agent-factory/src/base/util.ts:207` · function · ×8 files · ×10 uses

```ts
export function addUsage(a: Usage, b: Usage | null): Usage
```

`a` plus `b`, null when both are.

**`attemptUndo`** · `packages/agent-factory/src/base/util.ts:93-99` · function · ×8 files · ×19 uses

```ts
export async function attemptUndo(leftovers: string[], what: string, step: () => Promise<unknown>): Promise<void>
```

Runs one step of an undo or clean-up: a failure adds `what` with its error to `leftovers` instead of throwing.

**`currentFactoryRoot`** · `packages/agent-factory/src/base/release-roots.ts:58-63` · function · ×8 files · ×12 uses

```ts
export async function currentFactoryRoot(): Promise<string>
```

The factory root of the current release, also when its folder is gone (the start then fails naming it); without a `current` link the running code's.

**`runJob`** · `packages/agent-factory/src/base/job.ts:125-135` · function · ×8 files · ×8 uses

```ts
export async function runJob<R>(kind: JobKind<R>, id: string, run: () => Promise<void>): Promise<never>
```

The runner process's main: `run` writes the kind's end, then the lock is given up and the process exits.

**`startJob`** · `packages/agent-factory/src/base/job.ts:70-96` · function · ×8 files · ×9 uses

```ts
export async function startJob<R>(
  kind: JobKind<R>,
  id: string,
  launch: {
    env: RunnerEnv;
    vars?: RunnerEnv;
    cwd: string;
    args?: string[];
    /** Writes the declaration; runs while the starter holds the lock. */
    declare?: () => Promise<void>;
    /** Undoes the declaration when the runner did not start. */
    discard?: () => Promise<void>;
  },
): Promise<void>
```

Starts job `id`'s runner under its lock: `declare` runs while this process holds it, `discard` undoes it when the runner did not start.

**`CardRow`** · `packages/agent-factory/src/base/card.ts:14` · type · ×7 files · ×21 uses

```ts
export type CardRow
```

**`closeEngine`** · `packages/agent-factory/src/base/engine.ts:94-101` · function · ×7 files · ×8 uses

```ts
export async function closeEngine(): Promise<void>
```

Ends this process's connection, if it made one; the engine service and its threads stay.

**`fileStamp`** · `packages/agent-factory/src/base/util.ts:19-22` · function · ×7 files · ×12 uses

```ts
export function fileStamp(path: string): string | null
```

What changes when a file is written: size and mtime; null when it is gone.

**`isCommitPresent`** · `packages/agent-factory/src/base/git.ts:323-325` · function · ×7 files · ×10 uses

```ts
export async function isCommitPresent(exec: Exec, root: string, commit: string): Promise<boolean>
```

Whether the repository still has `commit`, a hash or a ref.

**`loadSettings`** · `packages/agent-factory/src/base/config.ts:412-414` · function · ×7 files · ×7 uses

```ts
export async function loadSettings(repo: string): Promise<StoredSettings>
```

`committedSettings` without its source: what every reader of a repo's settings resolves over.

**`lockFile`** · `packages/agent-factory/src/base/lock.ts:20` · re-export · ×7 files · ×7 uses

**`readJob`** · `packages/agent-factory/src/base/job.ts:98-103` · function · ×7 files · ×9 uses

```ts
export async function readJob<R>(kind: JobKind<R>, id: string): Promise<Job<R>>
```

**`snapshotTree`** · `packages/agent-factory/src/base/git.ts:252-270` · function · ×7 files · ×8 uses

```ts
export async function snapshotTree(exec: Exec, root: string, { trackedOnly = false } = {}): Promise<string>
```

Tree id of the working tree of `root` as it is now: tracked and untracked files, ignored ones left out; under
`trackedOnly` exactly the files of its index, one deleted only on disk as staged. Staged in a scratch copy of its index: the checkout's own index stays as it is.

**`CommandResult`** · `packages/agent-factory/src/base/run.ts:88-100` · interface · ×6 files · ×11 uses

```ts
export interface CommandResult
```

**`LaunchFact`** · `packages/agent-factory/src/base/run-facts.ts:38-47` · type · ×6 files · ×16 uses

```ts
export type LaunchFact
```

**`PiEvent`** · `packages/agent-factory/src/base/pi-events.ts:9` · type · ×6 files · ×22 uses

```ts
export type PiEvent
```

One object of an agent's event stream.

**`byId`** · `packages/agent-factory/src/base/util.ts:230-239` · function · ×6 files · ×6 uses

```ts
export function byId<T>(items: readonly T[], idOf: (item: T) => string, id: unknown, noun: string): T
```

The item whose id is `id` or starts with it; an empty id is `invalid`, none `not_found`, several `invalid`.

**`checkedOutBranch`** · `packages/agent-factory/src/base/git.ts:54-59` · function · ×6 files · ×6 uses

```ts
export async function checkedOutBranch(exec: Exec, cwd: string | undefined): Promise<string>
```

The short name of the branch checked out in `cwd`: a linked worktree answers its own.

**`connectEngine`** · `packages/agent-factory/src/base/engine.ts:55-68` · function · ×6 files · ×6 uses

```ts
export function connectEngine(log: (line: string) => void): Promise<Engine | null>
```

The engine of this process; null when it cannot be reached.

**`duration`** · `packages/agent-factory/src/base/util.ts:161-164` · function · ×6 files · ×37 uses

```ts
export function duration(ms: number): string
```

Milliseconds as whole minutes, rounded: `41m`, `1h06m`.

**`isSandboxCall`** · `packages/agent-factory/src/base/run.ts:47-49` · function · ×6 files · ×8 uses

```ts
export function isSandboxCall(): boolean
```

Whether a sandbox calls: the call answers from what is recorded and leaves catching up to the next normal call.

**`roleTier`** · `packages/agent-factory/src/base/settings.ts:252-258` · function · ×6 files · ×6 uses

```ts
export function roleTier(settings: ModelSettings, role: ModelRole, tier?: Tier): Tier
```

The tier `role` runs on. `tier`: a task's `model`, one of `roles.coder` (refused otherwise), absent its last.

**`snapshotCommit`** · `packages/agent-factory/src/base/git.ts:273-277` · function · ×6 files · ×7 uses

```ts
export async function snapshotCommit(exec: Exec, root: string, message: string, options?: { trackedOnly: boolean }): Promise<string>
```

The working tree of `root` (`snapshotTree`) as a commit on HEAD; no branch, index or file is touched.

**`timedOut`** · `packages/agent-factory/src/base/run.ts:116-119` · function · ×6 files · ×6 uses

```ts
export function timedOut(what: string, ms: number): string
```

Records that `what` ran into its limit `ms`; answers it as text for the step's error.

**`treeDiff`** · `packages/agent-factory/src/base/git.ts:448-460` · function · ×6 files · ×8 uses

```ts
export async function treeDiff(exec: Exec, root: string, base: string, tree: string): Promise<TaskDiff>
```

The tree `tree` (`snapshotTree`: untracked files included) against `base`. `LOCKFILES` go last in the patch.

**`waveLockPath`** · `packages/agent-factory/src/base/home.ts:64-66` · function · ×6 files · ×15 uses

```ts
export function waveLockPath(id: string): string
```

The wave runner's lock: whoever holds it is the wave's one runner.

**`GateFact`** · `packages/agent-factory/src/base/run-facts.ts:61-73` · type · ×5 files · ×18 uses

```ts
export type GateFact
```

**`RuntimeSpan`** · `packages/agent-factory/src/base/run-facts.ts:55-59` · type · ×5 files · ×9 uses

```ts
export type RuntimeSpan
```

**`TaskDiff`** · `packages/agent-factory/src/base/git.ts:438-445` · interface · ×5 files · ×12 uses

```ts
export interface TaskDiff
```

**`agentEngine`** · `packages/agent-factory/src/base/engine.ts:42-52` · function · ×5 files · ×7 uses

```ts
export async function agentEngine(log: (line: string) => void): Promise<Engine>
```

The engine an agent runs on.

**`appendToolFailure`** · `packages/agent-factory/src/base/run-facts.ts:188-192` · function · ×5 files · ×5 uses

```ts
export async function appendToolFailure(store: string | null, failure: { tool: string; action: string; error: string; agent: string }, by: string): Promise<void>
```

**`git`** · `packages/agent-factory/src/base/base-test-kit.ts:95-97` · function · ×5 files · ×34 uses

```ts
export function git(cwd: string, ...args: string[]): string
```

**`kiloTokens`** · `packages/agent-factory/src/base/util.ts:190-192` · function · ×5 files · ×11 uses

```ts
export function kiloTokens(tokens: number): string
```

`115k`.

**`mergeTrees`** · `packages/agent-factory/src/base/git.ts:135-142` · function · ×5 files · ×10 uses

```ts
export async function mergeTrees(exec: Exec, cwd: string, base: string | null, ours: string, theirs: string, { prefersOurs = false } = {}): Promise<{ tree: string; conflicts: string[] }>
```

`git merge-tree --write-tree` of `theirs` onto `ours` from `base` (commits or trees): the tree and the conflicting
paths. A `base` of null is every merge base git finds. `prefersOurs` takes `ours` where lines conflict.

**`onPath`** · `packages/agent-factory/src/base/spawn.ts:26-28` · function · ×5 files · ×6 uses

```ts
export function onPath(binary: string): string | null
```

`Bun.which` reads the PATH the process started with unless it is given the current one.

**`readRunFacts`** · `packages/agent-factory/src/base/run-facts.ts:379-395` · function · ×5 files · ×6 uses

```ts
export async function readRunFacts(scope: { wave: string } | "all", options: { samples?: TimeWindow } = {}): Promise<RunFacts>
```

The recorded facts of one wave (plus the spec inputs of the plan its `wave` fact names, and its sessions' context
changes) or of every wave, with the machine samples of `options.samples`.
An empty store answers empty lists; a record file that exists but cannot be read throws.

**`registerRepo`** · `packages/agent-factory/src/base/home.ts:83-85` · function · ×5 files · ×5 uses

```ts
export async function registerRepo(repo: string): Promise<void>
```

Registers `repo` (a primary checkout): its registration file, empty.

**`registeredRepos`** · `packages/agent-factory/src/base/home.ts:88-93` · function · ×5 files · ×8 uses

```ts
export async function registeredRepos(): Promise<string[]>
```

The registered repositories, sorted.

**`repoDirName`** · `packages/agent-factory/src/base/home.ts:69-71` · function · ×5 files · ×5 uses

```ts
export function repoDirName(repo: string): string
```

Pi's directory name of a path (`/a/b` -> `--a-b--`): one sessions folder per repository, as genai-host names it.

**`startInRelease`** · `packages/agent-factory/src/base/release-call.ts:67-72` · function · ×5 files · ×8 uses

```ts
export async function startInRelease<Result>(root: string, action: string, params: Record<string, unknown>, caller: StartCaller, startHere: () => Promise<Result>): Promise<Result>
```

Does the work of the starting `action` in the release at `root`: `startHere` when that is the running code, else that release's CLI.

**`taskBase`** · `packages/agent-factory/src/base/git.ts:381-388` · function · ×5 files · ×10 uses

```ts
export async function taskBase(exec: Exec, root: string, task: TaskBaseInput, head = "HEAD"): Promise<string>
```

The commit the task's own change sits on: its stack commit, else the merge base of HEAD and its target branch. What
is in it is not the task's. The diff is taken against it, and `factory.yaml` and the role prompts are read from it.
A conflict task's merge base gets `mergesIn` merged in with its markers: what that commit brought is no change of the
task, also once its branch left the commit it started on.

**`wavePath`** · `packages/agent-factory/src/base/home.ts:51-53` · function · ×5 files · ×13 uses

```ts
export function wavePath(id: string): string
```

The wave's log, behind the link `<wavesDir>/<id>` to its home.

**`ASSIGNMENT_ENV`** · `packages/agent-factory/src/base/thread-record.ts:9` · constant · ×4 files · ×7 uses

```ts
export const ASSIGNMENT_ENV
```

Set only in the environment of a factory agent's commands: the absolute path of the assignment file.

**`CONFIG_PATH`** · `packages/agent-factory/src/base/git.ts:28` · constant · ×4 files · ×19 uses

```ts
export const CONFIG_PATH
```

The factory's configuration of a repository, read from its commits (`config.ts`).

**`CommandRunner`** · `packages/agent-factory/src/base/run.ts:209-239` · class · ×4 files · ×5 uses

```ts
export class CommandRunner
```

**`FactoryErrorCode`** · `packages/agent-factory/src/base/util.ts:28` · type · ×4 files · ×3 uses

```ts
export type FactoryErrorCode
```

**`HandOverFact`** · `packages/agent-factory/src/base/run-facts.ts:93-106` · type · ×4 files · ×13 uses

```ts
export type HandOverFact
```

How one opened turn's hand-over ended (contract hand-over-build).

**`abortLeftoverRebase`** · `packages/agent-factory/src/base/git.ts:433-436` · function · ×4 files · ×5 uses

```ts
export async function abortLeftoverRebase(exec: Exec, root: string): Promise<void>
```

Aborts a rebase that a killed merge left behind in `root`. `exec` must be one a cancel does not stop.

**`agentChildEnv`** · `packages/agent-factory/src/base/agent-values.ts:104-108` · function · ×4 files · ×6 uses

```ts
export function agentChildEnv(): Record<string, string | undefined>
```

The environment of a child process an extension starts: the pi's own, its agent values from the assignment.

**`agentValue`** · `packages/agent-factory/src/base/agent-values.ts:78-82` · function · ×4 files · ×20 uses

```ts
export function agentValue(name: AgentValueName): string | undefined
```

**`cacheHitRate`** · `packages/agent-factory/src/base/util.ts:216-220` · function · ×4 files · ×4 uses

```ts
export function cacheHitRate(usage: Usage | null): number | null
```

Cache reads over all input tokens (input + cacheRead + cacheWrite), 0..1; null without input tokens.

**`contentText`** · `packages/agent-factory/src/base/util.ts:114-121` · function · ×4 files · ×5 uses

```ts
export function contentText(content: unknown): string
```

The text of a message's or tool result's content.

**`isAssistantEnd`** · `packages/agent-factory/src/base/pi-events.ts:13` · constant · ×4 files · ×4 uses

```ts
export const isAssistantEnd
```

**`isTaskRole`** · `packages/agent-factory/src/base/run-facts.ts:206-208` · function · ×4 files · ×5 uses

```ts
export function isTaskRole(role: string): boolean
```

Whether an agent of `role` works on one task.

**`lockHolderPid`** · `packages/agent-factory/src/base/lock.ts:20` · re-export · ×4 files · ×4 uses

**`mergeCommit`** · `packages/agent-factory/src/base/git.ts:149-153` · function · ×4 files · ×4 uses

```ts
export async function mergeCommit(exec: Exec, cwd: string, ours: string, theirs: string, message: string, mergeBase?: string): Promise<{ commit: string | null; conflicts: string[] }>
```

The commit merging `theirs` into `ours` (first parent `ours`), built without a worktree; null with the conflicting
paths. `mergeBase` (a commit or tree) replaces the merge bases git finds: two branches that both merged the same others
have several, and one of them alone would show changes both sides hold as conflicts.

**`procAlive`** · `packages/agent-factory/src/base/lock.ts:20` · re-export · ×4 files · ×4 uses

**`procStart`** · `packages/agent-factory/src/base/lock.ts:20` · re-export · ×4 files · ×5 uses

**`recordLandedCommits`** · `packages/agent-factory/src/base/landed-commits.ts:38-55` · function · ×4 files · ×4 uses

```ts
export async function recordLandedCommits(commits: readonly Omit<LandedCommit, "at">[]): Promise<void>
```

Appends those not recorded yet (same `repo` and `commit`), so a landing that is finished later records once. `at` is stamped here.

**`releaseOfPath`** · `packages/agent-factory/src/base/release-roots.ts:27-29` · function · ×4 files · ×5 uses

```ts
export function releaseOfPath(path: string): string | null
```

The commit of the release that holds `path`, null for a path outside every release.

**`removeWorktree`** · `packages/agent-factory/src/base/git.ts:574-582` · function · ×4 files · ×6 uses

```ts
export async function removeWorktree(exec: Exec, repo: string, path: string): Promise<void>
```

Removes the worktree `path` of `repo` whatever it holds: its package snapshots, its folder (also one git left behind)
and git's note of it. A path that does not exist is no error; throws when the folder or the note stays.
- Refuses a repository's main working tree (its `.git` is a directory): the folder would go with its repository

**`until`** · `packages/agent-factory/src/base/base-test-kit.ts:146-152` · function · ×4 files · ×6 uses

```ts
export async function until(check: () => boolean | Promise<boolean>, timeoutMs = 30_000): Promise<void>
```

**`wavesDir`** · `packages/agent-factory/src/base/home.ts:46-48` · function · ×4 files · ×18 uses

```ts
export function wavesDir(): string
```

What runs of every wave: the links to the waves' homes, their runners' logs and locks, their markers.

**`withLeftovers`** · `packages/agent-factory/src/base/util.ts:102-107` · function · ×4 files · ×6 uses

```ts
export function withLeftovers(error: unknown, leftovers: readonly string[]): unknown
```

`error` itself, its message now also naming what an undo after it left over; its class and code stay.

**`worktreeChanges`** · `packages/agent-factory/src/base/git.ts:423-425` · function · ×4 files · ×8 uses

```ts
export async function worktreeChanges(exec: Exec, root: string, untracked: boolean): Promise<boolean>
```

True when tracked files in `root` differ from HEAD, staged or not; with `untracked`, also untracked files that are not
ignored (explicit: porcelain follows `status.showUntrackedFiles` and `git clean` does not).

**`AgentValueName`** · `packages/agent-factory/src/base/agent-values.ts:51` · type · ×3 files · ×4 uses

```ts
export type AgentValueName
```

**`GIT_ENV`** · `packages/agent-factory/src/base/base-test-kit.ts:86-93` · constant · ×3 files · ×5 uses

```ts
export const GIT_ENV
```

The git identity and config every fixture runs git with.

**`LANDED_HISTORY_MERGE`** · `packages/agent-factory/src/base/run.ts:35` · constant · ×3 files · ×4 uses

```ts
export const LANDED_HISTORY_MERGE
```

The merge to tell an agent or person to run: their shell has no `LANDED_HISTORY_ENV`, without which it reports conflicts the factory's merge has not.

**`TimeWindow`** · `packages/agent-factory/src/base/run-facts.ts:137` · type · ×3 files · ×21 uses

```ts
export type TimeWindow
```

ISO times; `from` belongs to it, `to` does not.

**`agentConfig`** · `packages/agent-factory/src/base/settings.ts:145-151` · function · ×3 files · ×3 uses

```ts
export function agentConfig(): AgentConfig
```

The shipped `agents` with each key the machine file sets replaced; `~/` expanded in every path.

**`assertCheckoutReady`** · `packages/agent-factory/src/base/git.ts:404-410` · function · ×3 files · ×4 uses

```ts
export async function assertCheckoutReady(exec: Exec, root: string, branch: string): Promise<void>
```

Throws unless `root` is on `branch` with no merge, cherry-pick, revert or rebase in progress.

**`conflictMarkerFiles`** · `packages/agent-factory/src/base/git.ts:489-500` · function · ×3 files · ×4 uses

```ts
export async function conflictMarkerFiles(exec: Exec, root: string, base: string, head: string): Promise<string[]>
```

The files of `base..head` whose added lines hold a merge's conflict markers, sorted: `git diff --check` reports a
marker line and the file at `head` opens a conflict (`<<<<<<<`). A lone `=======` (a setext heading) is no conflict.

**`copyRepoTemplate`** · `packages/agent-factory/src/base/base-test-kit.ts:222-236` · function · ×3 files · ×3 uses

```ts
export function copyRepoTemplate(repo: string, key: string, build: (template: string) => void): void
```

Makes `repo` as `build` does, which gets an empty repo with `main` unborn. The process's first call per `key` builds,
so a key names the whole content; each repo is a copy of its own. `build` leaves no linked worktree and no absolute
path behind: the copy lies elsewhere.

**`heldTargetCommit`** · `packages/agent-factory/src/base/git.ts:331-333` · function · ×3 files · ×3 uses

```ts
export function heldTargetCommit(exec: Exec, root: string, { mainBranch }: Pick<TaskGit, "mainBranch">, head = "HEAD"): Promise<string>
```

The latest commit of the target branch that `head` holds.

**`hookTimeoutMs`** · `packages/agent-factory/src/base/config.ts:103-105` · function · ×3 files · ×5 uses

```ts
export function hookTimeoutMs(): number
```

The limit of one hook run (`after_create`, `after_merge`): 10 min, `FACTORY_HOOK_TIMEOUT_MS` in tests.

**`initDraft`** · `packages/agent-factory/src/base/draft.ts:12-19` · function · ×3 files · ×3 uses

```ts
export function initDraft(root: string): { text: string; source: string }
```

`source` is the script the gates come from, empty when the template is left as it is.

**`jsonLines`** · `packages/agent-factory/src/base/util.ts:16` · re-export · ×3 files · ×4 uses

**`linkDependencies`** · `packages/agent-factory/src/base/dependency-checkouts.ts:31-40` · function · ×3 files · ×3 uses

```ts
export async function linkDependencies(dir: string, plan: string, dependencies: readonly WaveDependency[]): Promise<void>
```

Makes `<dir>/.deps/` hold exactly a link per dependency to its shared read-only checkout of `plan` (the plan name), creating checkouts that are missing.

**`loadDefaults`** · `packages/agent-factory/src/base/settings.ts:100-110` · function · ×3 files · ×3 uses

```ts
export function loadDefaults(): ModelSettings
```

The factory's default tiers and roles: every tier and role named.

**`mergePreferringOurs`** · `packages/agent-factory/src/base/git.ts:210-213` · function · ×3 files · ×3 uses

```ts
export async function mergePreferringOurs(exec: Exec, repo: string, mergeBase: string | null, ours: string, theirs: string): Promise<string>
```

The tree of `theirs` merged into the commit `ours` from `mergeBase` (as in `mergeTrees`), without a conflict: `ours`' lines where both
conflict, and `ours`' whole file where one side deleted it, which preferring lines does not settle.

**`messageMarksDir`** · `packages/agent-factory/src/base/home.ts:56-58` · function · ×3 files · ×3 uses

```ts
export function messageMarksDir(): string
```

Holds a marker file per session a message arrived for, rewritten at each and watched by the session's notifiers.

**`parseFactoryYaml`** · `packages/agent-factory/src/base/config.ts:283-285` · function · ×3 files · ×3 uses

```ts
export function parseFactoryYaml(text: string): FactoryConfig
```

`factory.yaml` text as `parseFactoryConfig` reads it. Throws an `Error` starting `factory.yaml:`.

**`piUsage`** · `packages/agent-factory/src/base/util.ts:223-227` · function · ×3 files · ×3 uses

```ts
export function piUsage(raw: unknown): Usage | null
```

Pi's `usage` of one assistant message, a field it left out counted 0; null without one.

**`quantile`** · `packages/agent-factory/src/base/util.ts:152-158` · function · ×3 files · ×6 uses

```ts
export function quantile(sorted: readonly number[], share: number): number | null
```

The value at `share` (0 to 1) of ascending `sorted`, interpolated linearly at position (n − 1) × share; null for none.

**`readCommands`** · `packages/agent-factory/src/base/run-facts.ts:361-363` · function · ×3 files · ×3 uses

```ts
export async function readCommands(wave: string | null): Promise<CommandFact[]>
```

The recorded commands of wave `wave`, null: of the work outside waves. Empty without a record.

**`recordTimeoutsIn`** · `packages/agent-factory/src/base/run.ts:107-109` · function · ×3 files · ×4 uses

```ts
export function recordTimeoutsIn(record: (timeout: Timeout) => void): void
```

Where this process records the timeouts that end a step: a task's session (its Pi), a wave's log (its runner).

**`removeHome`** · `packages/agent-factory/src/base/base-test-kit.ts:119-144` · function · ×3 files · ×3 uses

```ts
export function removeHome(home: string): void
```

Stops every process whose command line holds `home` (a unique temporary directory), then removes it.

**`requireModels`** · `packages/agent-factory/src/base/models.ts:59-67` · function · ×3 files · ×4 uses

```ts
export async function requireModels(models: Record<string, string | undefined>): Promise<void>
```

Refuses (`refused`, one sentence) when the list is empty or a given model is not on it, naming it by its key (a
role or a tier). A key without a model passes.

**`restoreEnv`** · `packages/agent-factory/src/base/base-test-kit.ts:105-108` · function · ×3 files · ×3 uses

```ts
export function restoreEnv(saved: NodeJS.ProcessEnv): void
```

Sets the environment back to `saved`: a variable set since is removed.

**`splitModelId`** · `packages/agent-factory/src/base/models.ts:17-20` · function · ×3 files · ×4 uses

```ts
export function splitModelId(modelId: string): { provider: string | null; model: string }
```

The two halves of a `provider/model` id, split at the first slash (a model's name may hold more); `provider` null without one.

**`stopProcesses`** · `packages/agent-factory/src/base/spawn.ts:248-267` · function · ×3 files · ×3 uses

```ts
export async function stopProcesses(find: () => Promise<number[]>, what: string): Promise<void>
```

Ends the runners `find` lists: SIGTERM, SIGKILL after 10 s, an error after 10 s more. Each pass signals the ones it
has not yet: a runner that appears meanwhile (a task's runner that ends pokes its wave) is stopped too.

**`taskFactoryRoot`** · `packages/agent-factory/src/base/release-roots.ts:72-75` · function · ×3 files · ×4 uses

```ts
export async function taskFactoryRoot(wave: string | null): Promise<string>
```

The factory root a runner of a task of `wave` starts from: the live wave runner's, else the current release's.

**`worktreePath`** · `packages/agent-factory/src/base/git.ts:590-592` · function · ×3 files · ×3 uses

```ts
export function worktreePath(repo: string, name: string): string
```

Where a worktree named `name` of `repo` lies when `agent-worktree` does not choose.

**`AgentReading`** · `packages/agent-factory/src/base/run-facts.ts:53` · type · ×2 files · ×2 uses

```ts
export type AgentReading
```

What an agent's processes used from the start of this launch of `session` until `at`; a later reading replaces it.
`firstRequestMs`: from the launch to the agent's first model request; null while it made none, absent in older readings.

**`BRAINSTORM_DIFF`** · `packages/agent-factory/src/base/card.ts:10` · constant · ×2 files · ×3 uses

```ts
export const BRAINSTORM_DIFF
```

The type of the session message whose card shows what changed in the session's brainstorm.

**`CHANGELOG_FILE`** · `packages/agent-factory/src/base/git.ts:25` · constant · ×2 files · ×5 uses

```ts
export const CHANGELOG_FILE
```

The changelog a landing writes into its commit.

**`CLI_ENTRY`** · `packages/agent-factory/src/base/release-call.ts:15` · constant · ×2 files · ×2 uses

```ts
export const CLI_ENTRY
```

The entry of the CLI below a factory root.

**`CardFinding`** · `packages/agent-factory/src/base/card.ts:15` · type · ×2 files · ×3 uses

```ts
export type CardFinding
```

**`CardTask`** · `packages/agent-factory/src/base/card.ts:19` · type · ×2 files · ×3 uses

```ts
export type CardTask
```

A wave's task; `commit` the one it landed, absent when it landed none.

**`CardTone`** · `packages/agent-factory/src/base/card.ts:13` · type · ×2 files · ×5 uses

```ts
export type CardTone
```

**`ERROR_TAIL_CHARS`** · `packages/agent-factory/src/base/util.ts:25` · constant · ×2 files · ×3 uses

```ts
export const ERROR_TAIL_CHARS
```

How much of a failed command's output an error message keeps.

**`FactoryErrorDetail`** · `packages/agent-factory/src/base/util.ts:39` · type · ×2 files · ×2 uses

```ts
export type FactoryErrorDetail
```

- `force`: a refused `tasks.remove` that `force: true` would carry out
- `field`: the field of the setup form an invalid value stands in, its path joined by dots
- `noWorktree`: a refused `workspaces.open` whose session belongs in the main checkout
- `unrelatedHistory`: a workspace whose branch shares no commit with its target; its agent can still work and move the branch

**`Job`** · `packages/agent-factory/src/base/job.ts:38-42` · interface · ×2 files · ×2 uses

```ts
export interface Job<JobRecord>
```

**`LandedCommit`** · `packages/agent-factory/src/base/landed-commits.ts:11-33` · interface · ×2 files · ×4 uses

```ts
export interface LandedCommit
```

**`OrchestratorTurnFact`** · `packages/agent-factory/src/base/run-facts.ts:78-90` · type · ×2 files · ×4 uses

```ts
export type OrchestratorTurnFact
```

One launched turn of a wave's orchestrator, its changelog entry included.

**`PromptPart`** · `packages/agent-factory/src/base/run-facts.ts:35` · type · ×2 files · ×2 uses

```ts
export type PromptPart
```

A part of an agent's first context: what it is and its size.

**`WAVE_TIERS`** · `packages/agent-factory/src/base/settings.ts:24` · constant · ×2 files · ×2 uses

```ts
export const WAVE_TIERS: readonly Tier[]
```

The tiers a role and a wave's task may run on: mini serves only scouts whose caller asks for it and `tasks.start` tasks, cheap no agent.

**`agentValues`** · `packages/agent-factory/src/base/agent-values.ts:97-101` · function · ×2 files · ×2 uses

```ts
export function agentValues(): Record<string, string>
```

Every current value, for the environment of a child process.

**`allEnded`** · `packages/agent-factory/src/base/util.ts:87-90` · function · ×2 files · ×7 uses

```ts
export async function allEnded<Steps extends readonly unknown[] | []>(steps: Steps): Promise<{ -readonly [Index in keyof Steps]: Awaited<Steps[Index]> }>
```

The results of steps that run at once. A failure is thrown only when all have ended, so no step still writes while the
caller cleans up; of several the one listed first is thrown.

**`caseDigits`** · `packages/agent-factory/src/base/base-test-kit.ts:69` · constant · ×2 files · ×4 uses

```ts
export const caseDigits
```

`n` as the last group of an id: 12 digits.

**`caseSerial`** · `packages/agent-factory/src/base/base-test-kit.ts:66` · constant · ×2 files · ×7 uses

```ts
export const caseSerial
```

The running test's serial, 1 and up; 0 outside a `caseTests` body.

**`changedTree`** · `packages/agent-factory/src/base/git.ts:159-169` · function · ×2 files · ×3 uses

```ts
export async function changedTree(exec: Exec, repo: string, source: string, change: (env: Record<string, string>, scratchDir: string) => Promise<unknown>): Promise<string>
```

The tree of `source` (a commit or tree) with `change` made to it in a scratch index: no worktree, index or branch is
touched. `change` runs git with `env`; `scratchDir` is removed afterwards.

**`checked`** · `packages/agent-factory/src/base/util.ts:67-71` · function · ×2 files · ×2 uses

```ts
export function checked<T>(validator: Validator<T>, value: unknown, name: string): T
```

`value` when `validator` accepts it, else `invalid`: `<name>: <field> <why>; ...`, the field a dotted JSON Pointer
(`/tasks/0/key` reads `tasks.0.key`), the root `params`.

**`commitSubjects`** · `packages/agent-factory/src/base/git.ts:298-303` · function · ×2 files · ×2 uses

```ts
export async function commitSubjects(exec: Exec, repo: string, base: string, tip: string, files: readonly string[]): Promise<string>
```

The subjects of `base..tip`'s commits on `files` as bullets, at most `SUBJECTS_SHOWN`.

**`commitsBehindRelease`** · `packages/agent-factory/src/base/release-roots.ts:43-52` · function · ×2 files · ×2 uses

```ts
export async function commitsBehindRelease(repo: string, current: string | null, head: string, packageDir: string): Promise<{ hash: string; subject: string }[]>
```

The commits of `head` that the release `current` lacks and that touch what the factory in `packageDir` runs on, newest
first; without a release, all of `head`'s.

**`coresUsed`** · `packages/agent-factory/src/base/machine-usage.ts:151-155` · function · ×2 files · ×2 uses

```ts
export function coresUsed({ usage, startedAt, endedAt }: Pick<CommandFact, "usage" | "startedAt" | "endedAt">): number | null
```

The cores a recorded command used on average, its CPU time over its run time; null when it was not measured.

**`create`** · `packages/agent-factory/src/base/store.ts:41-43` · function · ×2 files · ×2 uses

```ts
export async function create(store: string, dirs: readonly string[]): Promise<void>
```

Creates `store` when missing and declares `dirs` in it; idempotent.

**`factoryPackageDir`** · `packages/agent-factory/src/base/git.ts:72-87` · function · ×2 files · ×5 uses

```ts
export async function factoryPackageDir(exec: Exec, repo: string, commit: string): Promise<string>
```

The folder of the factory's package in `commit` of `repo`: the nearest package.json up to two folders deep named
`agent-factory` (a monorepo, e.g. `packages/agent-factory`), else `""`: the repository's root is the factory.

**`facts`** · `packages/agent-factory/src/base/store.ts:46-54` · function · ×2 files · ×4 uses

```ts
export async function facts(store: string, path: string): Promise<{ id: string; text: string }[]>
```

The facts of the memory `path`, newest first; none when it does not exist.

**`handLockFile`** · `packages/agent-factory/src/base/lock.ts:20` · re-export · ×2 files · ×2 uses

**`jobsOf`** · `packages/agent-factory/src/base/job.ts:106-114` · function · ×2 files · ×2 uses

```ts
export async function jobsOf<R>(kind: JobKind<R>, origin: string): Promise<Job<R>[]>
```

The jobs Pi session `origin` started; a job whose record is gone or cannot be read is skipped, the latter logged.

**`lastSlotDir`** · `packages/agent-factory/src/base/session-move.ts:17` · constant · ×2 files · ×3 uses

```ts
export const lastSlotDir
```

The slot folder the session ran in last, null before its first run.

**`linkedCommit`** · `packages/agent-factory/src/base/release-roots.ts:35-37` · function · ×2 files · ×6 uses

```ts
export async function linkedCommit(name: string): Promise<string | null>
```

The commit the link `name` (`current`, `previous`) points at, null without one.

**`linkedDependencies`** · `packages/agent-factory/src/base/dependency-checkouts.ts:43-50` · function · ×2 files · ×2 uses

```ts
export async function linkedDependencies(dir: string): Promise<{ plan: string; dependencies: WaveDependency[] } | undefined>
```

What `linkDependencies` linked into `<dir>/.deps/`, read back from the links; undefined when it holds none.

**`lockRunner`** · `packages/agent-factory/src/base/lock.ts:23-27` · function · ×2 files · ×2 uses

```ts
export async function lockRunner(path: string, id: string): Promise<number | null>
```

The runner holding the lock file `path`: its pid when that process runs with `id` among its arguments, else null.

**`logFailedWrite`** · `packages/agent-factory/src/base/run-facts.ts:195-201` · function · ×2 files · ×2 uses

```ts
export async function logFailedWrite(tool: string, action: string, error: unknown): Promise<void>
```

Reports that `tool` could not write its `action` line; never throws.

**`ls`** · `packages/agent-factory/src/base/store.ts:57-66` · function · ×2 files · ×4 uses

```ts
export async function ls(store: string, dir?: string): Promise<{ dirs: string[]; facts: string[] } | null>
```

The listing of `dir` (the store's root when omitted): its subdirectories, its memories then documents; null when it does not exist.

**`messageMark`** · `packages/agent-factory/src/base/home.ts:61` · constant · ×2 files · ×2 uses

```ts
export const messageMark
```

The name of the session's marker in `messageMarksDir`.

**`moveSession`** · `packages/agent-factory/src/base/session-move.ts:32-43` · function · ×2 files · ×2 uses

```ts
export async function moveSession(session: Session, sessionFile: string | null, slotDir: string): Promise<void>
```

Points the session's folder at `slotDir`. Its file (null before its first run) is rewritten, atomically, only where it
names a slot no longer behind the folder: a header from before session folders, a resolved path in a tool's output.

**`patchSections`** · `packages/agent-factory/src/base/git.ts:463-470` · function · ×2 files · ×4 uses

```ts
export function patchSections(patch: string): { path: string; text: string }[]
```

The file sections of a `git diff` patch with the path each names (`diff --git a/<path> b/<path>`), in order.

**`pathsMatching`** · `packages/agent-factory/src/base/config.ts:340-343` · function · ×2 files · ×2 uses

```ts
export function pathsMatching(paths: string[], globs: string[]): string[]
```

The paths of `paths` that one of `globs` matches.

**`protectedPaths`** · `packages/agent-factory/src/base/config.ts:346-349` · function · ×2 files · ×2 uses

```ts
export function protectedPaths(paths: string[], globs: string[]): string[]
```

The paths of `paths` that a protected glob matches, and every rendered map file whatever the globs.

**`rateLimitError`** · `packages/agent-factory/src/base/pi-events.ts:23-26` · function · ×2 files · ×2 uses

```ts
export function rateLimitError(events: readonly PiEvent[]): string | null
```

The provider's rate-limit error that ended the run, null when it did not end on one.

**`readRecentCommands`** · `packages/agent-factory/src/base/run-facts.ts:353-358` · function · ×2 files · ×2 uses

```ts
export async function readRecentCommands(sinceMs: number): Promise<CommandFact[]>
```

The commands of all scopes that ended since `sinceMs`, read only from the ends of the files written since then.

**`readingsByLaunch`** · `packages/agent-factory/src/base/run-facts.ts:224-229` · function · ×2 files · ×2 uses

```ts
export function readingsByLaunch(launches: readonly LaunchFact[], readings: readonly AgentReading[]): Map<LaunchFact, AgentReading[]>
```

Each launch's readings, oldest first: a reading belongs to the latest launch of its session at or before it.

**`rebaseInProgress`** · `packages/agent-factory/src/base/git.ts:413-417` · function · ×2 files · ×4 uses

```ts
export async function rebaseInProgress(exec: Exec, root: string): Promise<string[] | null>
```

The conflicting (unmerged) files of a rebase in progress in `root`, or null when no rebase is in progress.

**`releasesDir`** · `packages/agent-factory/src/base/home.ts:41-43` · function · ×2 files · ×14 uses

```ts
export function releasesDir(): string
```

The factory's releases (`src/release.ts`): its link `current` names the commit every runner and Pi's plugin run.

**`reportIgnoredKeysTo`** · `packages/agent-factory/src/base/config.ts:293-296` · function · ×2 files · ×3 uses

```ts
export function reportIgnoredKeysTo(report: IgnoredKeysReport | null): void
```

Where this process tells which keys of `factory.yaml` it ignores, once per set of keys; null, as at its start: it ignores none and refuses the file.

**`requiredAgentValue`** · `packages/agent-factory/src/base/agent-values.ts:85-89` · function · ×2 files · ×10 uses

```ts
export function requiredAgentValue(name: AgentValueName): string
```

The value `name`; refused when the calling agent has none.

**`roleModel`** · `packages/agent-factory/src/base/settings.ts:261-263` · function · ×2 files · ×3 uses

```ts
export function roleModel(settings: ModelSettings, role: ModelRole, tier?: Tier): string
```

The model `role` runs on: the model of its `roleTier`.

**`runAfterCreate`** · `packages/agent-factory/src/base/config.ts:108-116` · function · ×2 files · ×2 uses

```ts
export async function runAfterCreate(exec: Exec, worktree: string, hooks?: string[][]): Promise<void>
```

Runs `hooks` (default: `hooks.after_create` of the worktree's `factory.yaml`) in `worktree`; throws on the first that fails.

**`runCallOutsideView`** · `packages/agent-factory/src/base/read-only-view.ts:185-214` · function · ×2 files · ×2 uses

```ts
export async function runCallOutsideView(): Promise<number | null>
```

Called by an entry before it does its work: in a read-only view, runs this process's own command line again outside
and answers its exit code. Null: the caller does the work itself.
- stdin and stdout are the caller's own, stderr passes through; an abort reaches the process outside as the signal that
  came here, one that came before its start right after it
- In the process outside: watches for the end of its caller

**`sessionFolder`** · `packages/agent-factory/src/base/session-move.ts:14` · constant · ×2 files · ×3 uses

```ts
export const sessionFolder
```

The folder the session works in: its header's cwd.

**`settingsSchema`** · `packages/agent-factory/src/base/settings.ts:81-83` · function · ×2 files · ×2 uses

```ts
export function settingsSchema(scope: Scope): Schema<StoredSettings>
```

The settings `scope` takes, each optional, no other key: an action's param and the check of committed settings.

**`shellWord`** · `packages/agent-factory/src/base/util.ts:248-250` · function · ×2 files · ×2 uses

```ts
export function shellWord(word: string): string
```

`word` as one word of a shell command, quoted where the shell would read it otherwise.

**`splitTitle`** · `packages/agent-factory/src/base/util.ts:179-182` · function · ×2 files · ×4 uses

```ts
export function splitTitle(title: string): { prefix: string; text: string }
```

A title split at its conventional prefix; no prefix leaves `prefix` empty.

**`stackBase`** · `packages/agent-factory/src/base/git.ts:355-360` · function · ×2 files · ×2 uses

```ts
export async function stackBase(exec: Exec, root: string, task: TaskBaseInput, head = "HEAD"): Promise<string | null>
```

The stack commit the task's own change sits on (`stackInHistory`): it holds predecessors' changes that are not the
task's. Null once a merge brought in target commits it does not hold: the change then sits on those.

**`stackInHistory`** · `packages/agent-factory/src/base/git.ts:339-349` · function · ×2 files · ×3 uses

```ts
export async function stackInHistory(exec: Exec, root: string, task: TaskBaseInput, head = "HEAD"): Promise<string | null>
```

The stack commit the task started on (`baseSha`) while it is in HEAD's history and not on the target, also after the
target was merged into the branch. Null otherwise, also once rebased off it or pruned.

**`startRunner`** · `packages/agent-factory/src/base/lock.ts:45-60` · function · ×2 files · ×3 uses

```ts
export async function startRunner(runner: RunnerStart): Promise<void>
```

Starts `bun <argv>` detached in `cwd` (`spawnDetached`), output appended to `log`, with the `runnerEnv` of
`env` plus `vars`, and hands it the lock file `lock`, which the caller holds. A runner that does not start
releases the lock and throws.

**`stopJob`** · `packages/agent-factory/src/base/job.ts:116-122` · function · ×2 files · ×2 uses

```ts
export async function stopJob<R>(kind: JobKind<R>, id: string): Promise<void>
```

**`targetMoved`** · `packages/agent-factory/src/base/git.ts:391-393` · function · ×2 files · ×3 uses

```ts
export async function targetMoved(exec: Exec, root: string, task: Pick<TaskGit, "mainBranch">): Promise<boolean>
```

Whether the target branch holds commits the task branch does not build on yet.

**`taskCoderTier`** · `packages/agent-factory/src/base/settings.ts:272-277` · function · ×2 files · ×2 uses

```ts
export function taskCoderTier(settings: ModelSettings, role: TaskRole, tier?: Tier): Tier
```

DECISION GATE: Coder tier of a `tasks.start` task: factory, the supervisor's tier when its role's TASK_TIERS has it, else the `coder` role's default

**`threadRecordIn`** · `packages/agent-factory/src/base/thread-record.ts:11` · constant · ×2 files · ×2 uses

```ts
export const threadRecordIn
```

**`toCents`** · `packages/agent-factory/src/base/util.ts:147-149` · function · ×2 files · ×5 uses

```ts
export function toCents(dollars: number | null | undefined): number | undefined
```

A cost in dollars as whole cents, the unit of `FactoryCard.cost`; undefined while unknown.

**`withoutPaths`** · `packages/agent-factory/src/base/util.ts:253-255` · function · ×2 files · ×2 uses

```ts
export function withoutPaths(text: string): string
```

Every absolute path in free text as `<path>` (one rule for the agent view and a wave's stage details).

**`worktreeChangedPaths`** · `packages/agent-factory/src/base/git.ts:478-480` · function · ×2 files · ×2 uses

```ts
export async function worktreeChangedPaths(exec: Exec, root: string, base: string): Promise<string[]>
```

The paths that differ between `base` and the working tree of `root` (`snapshotTree`: untracked files included).

**`AGENTS_SLICE`** · `packages/agent-factory/src/base/control-group.ts:17` · constant · ×1 files · ×1 uses

```ts
export const AGENTS_SLICE
```

Holds every runner `spawn.ts` starts, with the agents in them.

**`AGENT_VALUE_NAMES`** · `packages/agent-factory/src/base/agent-values.ts:54` · constant · ×1 files · ×1 uses

```ts
export const AGENT_VALUE_NAMES: readonly AgentValueName[]
```

Every variable name an agent's tools or hooks read as an agent value.

**`ALLOWED_GIT_TEXT`** · `packages/agent-factory/src/base/git-rules.ts:37` · constant · ×1 files · ×1 uses

```ts
export const ALLOWED_GIT_TEXT
```

**`AppSlots`** · `packages/agent-factory/src/base/config.ts:86-89` · interface · ×1 files · ×2 uses

```ts
export interface AppSlots
```

`command`: the pool's argv, its action and options appended; `apps`: each app's name and description.

**`AskParams`** · `packages/agent-factory/src/base/decision-ask.ts:28` · type · ×1 files · ×1 uses

```ts
export type AskParams
```

What an agent asks: `question` and, for a structured ask, the fields of `DECISION_ASK_PARAMS`.

**`CardKind`** · `packages/agent-factory/src/base/card.ts:12` · type · ×1 files · ×2 uses

```ts
export type CardKind
```

**`CardSection`** · `packages/agent-factory/src/base/card.ts:34` · type · ×1 files · ×4 uses

```ts
export type CardSection
```

One section of a plan's summary; `items` is never empty.

**`CardSpecification`** · `packages/agent-factory/src/base/card.ts:21-32` · type · ×1 files · ×1 uses

```ts
export type CardSpecification
```

One specification of a landed plan; `cost` in DOLLARS, unlike `FactoryCard.cost`.

**`CommandOptions`** · `packages/agent-factory/src/base/run.ts:73-86` · interface · ×1 files · ×1 uses

```ts
export interface CommandOptions
```

**`DECISION_ASK_PARAMS`** · `packages/agent-factory/src/base/decision-ask.ts:11-25` · constant · ×1 files · ×1 uses

```ts
export const DECISION_ASK_PARAMS
```

The fields that make an ask structured, beside its `question`.

**`FACTORY_ERROR_CODES`** · `packages/agent-factory/src/base/util.ts:27` · constant · ×1 files · ×1 uses

```ts
export const FACTORY_ERROR_CODES
```

**`FakePiEngine`** · `packages/agent-factory/src/base/base-test-kit.ts:250-257` · type · ×1 files · ×2 uses

```ts
export type FakePiEngine
```

A Pi engine on harness-bridge's fake native Pi, its agent and state dirs under a test's own dir.

**`KEYS`** · `packages/agent-factory/src/base/config.ts:135-215` · constant · ×1 files · ×1 uses

```ts
export const KEYS: Record<string, { schema: Schema; default?: unknown; form: FormFields }>
```

Every top-level key of `factory.yaml`, once: its schema and its default, which also stands for `null`. Any other key
is an error (a misspelt `task_gates` must not pass unnoticed), but for `readFactoryConfig` in a reporting process of an older release.

**`LOCKFILES`** · `packages/agent-factory/src/base/git.ts:31` · constant · ×1 files · ×1 uses

```ts
export const LOCKFILES
```

Lockfiles: their bodies are noise in a review and go last in a patch. A change to one makes a merge run `hooks.after_merge`.

**`MeasuredOptions`** · `packages/agent-factory/src/base/machine-usage.ts:32-47` · type · ×1 files · ×1 uses

```ts
export type MeasuredOptions
```

**`MeasuredResult`** · `packages/agent-factory/src/base/machine-usage.ts:53` · type · ×1 files · ×1 uses

```ts
export type MeasuredResult
```

**`PlanSpecInputs`** · `packages/agent-factory/src/base/run-facts.ts:108-112` · type · ×1 files · ×2 uses

```ts
export type PlanSpecInputs
```

**`RATE_LIMIT_PATTERN`** · `packages/agent-factory/src/base/pi-events.ts:11` · constant · ×1 files · ×1 uses

```ts
export const RATE_LIMIT_PATTERN
```

**`RELEASE_NAME`** · `packages/agent-factory/src/base/release-roots.ts:23` · constant · ×1 files · ×1 uses

```ts
export const RELEASE_NAME
```

The folder name of a release: its full commit.

**`RUN`** · `packages/agent-factory/src/base/base-test-kit.ts:184` · constant · ×1 files · ×4 uses

```ts
export const RUN
```

Part of every fixed id and session id of the tests: a concurrent test run (another worktree) never matches these runners.

**`RecordedCommand`** · `packages/agent-factory/src/base/machine-usage.ts:49` · type · ×1 files · ×2 uses

```ts
export type RecordedCommand
```

**`ReviewPreview`** · `packages/agent-factory/src/base/config.ts:91-96` · interface · ×1 files · ×4 uses

```ts
export interface ReviewPreview
```

**`SETTINGS`** · `packages/agent-factory/src/base/settings.ts:38-74` · constant · ×1 files · ×1 uses

```ts
export const SETTINGS: Record<string, { schema: Schema; default?: unknown; scopes: Scope[]; form: FormFields }>
```

Every setting, once: its schema, its default (none: resolved elsewhere), the scopes that take it, its fields in the setup form.

**`SLOT_HELD_ENV`** · `packages/agent-factory/src/base/run.ts:41` · constant · ×1 files · ×2 uses

```ts
export const SLOT_HELD_ENV
```

**`SpanKind`** · `packages/agent-factory/src/base/run-facts.ts:29` · type · ×1 files · ×1 uses

```ts
export type SpanKind
```

agent: launch to exit; slot_wait: before a launch; review_wait: a round before its reviewer; answer_wait: on a question; landing: a wave's landing, gates excluded.

**`StoreSeed`** · `packages/agent-factory/src/base/store-test-kit.ts:14` · type · ×1 files · ×1 uses

```ts
export type StoreSeed
```

**`TASK_RUNNER_ENTRY`** · `packages/agent-factory/src/base/release-roots.ts:81` · constant · ×1 files · ×1 uses

```ts
export const TASK_RUNNER_ENTRY
```

The entry of a task's runner below its factory root.

**`TASK_TIERS`** · `packages/agent-factory/src/base/settings.ts:26` · constant · ×1 files · ×1 uses

```ts
export const TASK_TIERS: Record<TaskRole, readonly Tier[]>
```

The tiers a `tasks.start` task may name, by its role.

**`TEST_JOBS_ENV`** · `packages/agent-factory/src/base/run.ts:40` · constant · ×1 files · ×1 uses

```ts
export const TEST_JOBS_ENV
```

Set in a booked command (`pool/core-budget.ts`): the cores it may use, and that what it runs books none of its own.

**`TaskFiles`** · `packages/agent-factory/src/base/config.ts:356-360` · interface · ×1 files · ×3 uses

```ts
export interface TaskFiles
```

**`TaskGit`** · `packages/agent-factory/src/base/git.ts:220` · type · ×1 files · ×1 uses

```ts
export type TaskGit
```

**`TokenPrices`** · `packages/agent-factory/src/base/run-facts.ts:36` · type · ×1 files · ×1 uses

```ts
export type TokenPrices
```

**`WAVE_RUNNER_ENTRY`** · `packages/agent-factory/src/base/release-roots.ts:78` · constant · ×1 files · ×1 uses

```ts
export const WAVE_RUNNER_ENTRY
```

The entry of a wave's runner below its factory root.

**`addAllArgs`** · `packages/agent-factory/src/base/git.ts:232-235` · function · ×1 files · ×1 uses

```ts
export async function addAllArgs(exec: Exec, root: string, env?: Record<string, string>): Promise<string[]>
```

`git add -A` arguments that leave out untracked nested repositories: one without a commit makes `add` fail, one
with a commit would be staged as a gitlink. Git lists both with a trailing slash.

**`agentConfigPath`** · `packages/agent-factory/src/base/settings.ts:140-142` · function · ×1 files · ×2 uses

```ts
export function agentConfigPath(): string
```

**`apply`** · `packages/agent-factory/src/base/store.ts:33-38` · function · ×1 files · ×1 uses

```ts
export async function apply(store: string, ops: unknown[]): Promise<MemoryOpResult[]>
```

Applies `ops` to `store`; ops that succeed stay applied when others fail.

**`browserScope`** · `packages/agent-factory/src/base/spawn.ts:120-130` · function · ×1 files · ×1 uses

```ts
export function browserScope(command: string[]): string[]
```

The command line that runs `command`, which may start a browser, in a scope of its own in `BROWSER_SLICE`; the
command as it is without a user manager or `systemd-run`. A browser it starts stays in the scope and keeps it alive.

**`callCli`** · `packages/agent-factory/src/base/release-call.ts:57-61` · function · ×1 files · ×1 uses

```ts
export async function callCli<Result>(root: string, action: string, params: Record<string, unknown>, child: CliChild): Promise<Result>
```

Runs one core action in the CLI at `root` (`--call`: no role check, no view); throws the core's `FactoryError`.

**`caseTests`** · `packages/agent-factory/src/base/base-test-kit.ts:72-83` · function · ×1 files · ×2 uses

```ts
export function caseTests(setup?: () => void | Promise<void>): (name: string, body: () => unknown, timeoutMs?: number) => void
```

A `test` whose body (after `setup`, when given) runs in a scope of its own.

**`changeId`** · `packages/agent-factory/src/base/git.ts:506-511` · function · ×1 files · ×1 uses

```ts
export async function changeId(exec: Exec, root: string, base: string, tree: string): Promise<string>
```

The patch id of `tree` against `base` (`git patch-id --stable`): the same for the same change whatever `base` is,
so a rebase without conflict keeps it.

**`coderModels`** · `packages/agent-factory/src/base/settings.ts:267-269` · function · ×1 files · ×2 uses

```ts
export function coderModels(settings: ModelSettings, specs: readonly { key: string; model?: Tier }[]): Record<string, string>
```

The coder models of a wave's `specs`, by task; a task's tier the coder has not is refused.

**`commandName`** · `packages/agent-factory/src/base/machine-usage.ts:144-148` · function · ×1 files · ×1 uses

```ts
export function commandName(argv: readonly string[]): string
```

The name a command without a `command` of its own is recorded under: its first words.
Those after every leading `env NAME=value ...`, whose values can differ on every run.

**`commitSettings`** · `packages/agent-factory/src/base/base-test-kit.ts:239-247` · function · ×1 files · ×1 uses

```ts
export function commitSettings(repo: string, settings: StoredSettings): void
```

Commits `settings` as the whole `settings` section of `factory.yaml` on `repo`'s checked-out `main`, where the factory reads it.

**`commitTitlesIfPresent`** · `packages/agent-factory/src/base/git.ts:551-559` · function · ×1 files · ×1 uses

```ts
export async function commitTitlesIfPresent(exec: Exec, root: string, commits: readonly string[]): Promise<Map<string, { hash: string; title: string }>>
```

The short hash and subject line of each of `commits` (full hashes) still in the repository, by full hash: at most one git spawn.

**`committedFindingCategories`** · `packages/agent-factory/src/base/config.ts:407-409` · function · ×1 files · ×1 uses

```ts
export async function committedFindingCategories(repo: string): Promise<FindingCategories | undefined>
```

The `categories_findings` of the committed `factory.yaml` (`committedConfig`); undefined when not set.

**`committedSettings`** · `packages/agent-factory/src/base/config.ts:398-404` · function · ×1 files · ×1 uses

```ts
export async function committedSettings(repo: string): Promise<CommittedSettings>
```

The `settings` section of the committed `factory.yaml` (`committedConfig`); `{}` without the file or the section.

**`decisionAsk`** · `packages/agent-factory/src/base/decision-ask.ts:31-48` · function · ×1 files · ×1 uses

```ts
export function decisionAsk(params: AskParams): DecisionAsk | null
```

The structured ask in `params`, or null for a free-text ask; throws naming the first broken rule.

**`diffFileCounts`** · `packages/agent-factory/src/base/git.ts:521-527` · function · ×1 files · ×2 uses

```ts
export async function diffFileCounts(exec: Exec, root: string, base: string, tree: string): Promise<FileCounts[]>
```

Added and removed lines per changed path of `tree` against `base`, no renames.

**`diffFileCountsIfPresent`** · `packages/agent-factory/src/base/git.ts:545-548` · function · ×1 files · ×2 uses

```ts
export async function diffFileCountsIfPresent(exec: Exec, root: string, base: string, tree: string): Promise<FileCounts[] | null>
```

`diffFileCounts`, or null when the repository, `base` or `tree` is gone.

**`diffPaths`** · `packages/agent-factory/src/base/git.ts:473-475` · function · ×1 files · ×1 uses

```ts
export async function diffPaths(exec: Exec, root: string, base: string, tree: string): Promise<string[]>
```

The paths that differ between `base` and `tree`, in git's (byte-sorted) order. A rename lists both of its paths.

**`errorLine`** · `packages/agent-factory/src/base/util.ts:140-144` · function · ×1 files · ×1 uses

```ts
export function errorLine(output: string): string
```

The line of a failed command's output that states its error (of several the first: a cause follows its error), else its last line; "" without output.

**`factoryExtensions`** · `packages/agent-factory/src/base/settings.ts:219-221` · function · ×1 files · ×1 uses

```ts
export function factoryExtensions(): string[]
```

Pi's `-e` sources of every agent's Pi: the configured extensions in load order, an `npm:` one as its installed directory.

**`factoryGit`** · `packages/agent-factory/src/base/base-test-kit.ts:100-102` · function · ×1 files · ×1 uses

```ts
export function factoryGit(cwd: string, ...args: string[]): string
```

`git` as the factory runs it: a landed branch counts as merged (`LANDED_HISTORY_ENV`), where `git` sees the clean history.

**`fakePiEngine`** · `packages/agent-factory/src/base/base-test-kit.ts:259-269` · function · ×1 files · ×1 uses

```ts
export function fakePiEngine(dir: string): FakePiEngine
```

**`gitRefusal`** · `packages/agent-factory/src/base/git-rules.ts:48-59` · function · ×1 files · ×1 uses

```ts
export function gitRefusal(args: readonly string[]): string | null
```

Why `git <args>` is refused, or null when it is a read-only command.

**`handleTask`** · `packages/agent-factory/src/base/run-facts.ts:211-213` · function · ×1 files · ×1 uses

```ts
export function handleTask({ agent, role }: Pick<LaunchFact, "agent" | "role">): string | null
```

The task a coder's or documenter's handle (`<role>:<task id>`) names; null for any other agent.

**`holdFactoryCpuWeight`** · `packages/agent-factory/src/base/spawn.ts:88-91` · function · ×1 files · ×1 uses

```ts
export function holdFactoryCpuWeight(env: RunnerEnv = process.env, factoryGroup = sliceControlGroup(FACTORY_SLICE)): boolean
```

Makes `factory.slice` carry `RUNNER_CPU_WEIGHT` until logout; call it before placing a unit in one of its slices.
- Answers whether it had to set the weight; a weight that holds costs one file read
- Never throws or waits: the weight also reaches a slice that already runs, or that starts later

**`holdsFile`** · `packages/agent-factory/src/base/git.ts:216-218` · function · ×1 files · ×3 uses

```ts
export async function holdsFile(exec: Exec, repo: string, source: string, path: string): Promise<boolean>
```

Whether `source` (a commit or tree) holds the file `path`.

**`isScoutPi`** · `packages/agent-factory/src/base/agent-values.ts:92-94` · function · ×1 files · ×1 uses

```ts
export function isScoutPi(): boolean
```

Whether this pi runs a scout: a scout starts no scout.

**`leaveSlot`** · `packages/agent-factory/src/base/session-move.ts:26` · constant · ×1 files · ×1 uses

```ts
export const leaveSlot
```

Leaves the session's folder pointing nowhere: what still runs in it fails instead of reaching the slot's next holder.

**`linkTarget`** · `packages/agent-factory/src/base/release-roots.ts:32` · constant · ×1 files · ×3 uses

```ts
export const linkTarget
```

What the link `name` (`current`, `previous`) points at, relative to the releases folder: `<commit>` or `<commit>/<package dir>`.

**`loadModels`** · `packages/agent-factory/src/base/models.ts:39-48` · function · ×1 files · ×2 uses

```ts
export async function loadModels(): Promise<string[]>
```

A missing or empty file is `[]`. An invalid file throws an `Error` naming the file.

**`localBranches`** · `packages/agent-factory/src/base/git.ts:45-48` · function · ×1 files · ×1 uses

```ts
export async function localBranches(exec: Exec, cwd: string): Promise<string[]>
```

The names of the repository's local branches.

**`machineFactsDir`** · `packages/agent-factory/src/base/run-facts.ts:161` · constant · ×1 files · ×2 uses

```ts
export const machineFactsDir
```

**`machineName`** · `packages/agent-factory/src/base/run-facts.ts:170-172` · function · ×1 files · ×1 uses

```ts
export function machineName(): string
```

The name of this machine on every fact it writes.

**`markReleaseUse`** · `packages/agent-factory/src/base/release-users.ts:22-29` · function · ×1 files · ×1 uses

```ts
export async function markReleaseUse(codeDir: string): Promise<void>
```

Marks the release holding `codeDir` as used by this process; code outside the releases marks nothing.

**`mergeWithMarkers`** · `packages/agent-factory/src/base/git.ts:194-199` · function · ×1 files · ×3 uses

```ts
export async function mergeWithMarkers(exec: Exec, repo: string, ours: string, theirs: string, mergeBase: string | null = null): Promise<{ commit: string; conflicts: string[] }>
```

A commit on `ours`, its only parent, of `theirs` merged in with the conflict markers left, and the conflicting files.
A `factory.yaml` in conflict is `ours`' whole. `mergeBase` as in `mergeTrees`.

**`mergedTreeWithConfigOf`** · `packages/agent-factory/src/base/git.ts:185-188` · function · ×1 files · ×2 uses

```ts
export async function mergedTreeWithConfigOf(exec: Exec, repo: string, merged: { tree: string; conflicts: string[] }, side: string): Promise<string>
```

The tree to commit of a merge with conflicts (`mergeTrees`): `factory.yaml`, when it conflicts, whole as `side` (a commit)
holds it, absent when `side` has none; every other file keeps its markers.

**`modelsCommand`** · `packages/agent-factory/src/base/models.ts:92-125` · function · ×1 files · ×1 uses

```ts
export async function modelsCommand(args: string, ctx: ModelsCommandContext): Promise<void>
```

`/factory models [add <id> | remove <id> | set <id> ...]`; no args lists them. Reports through `ctx.ui.notify`.

**`noted`** · `packages/agent-factory/src/base/base-test-kit.ts:187-194` · function · ×1 files · ×3 uses

```ts
export function noted<T = unknown>(kind: string): T[]
```

What the played agents and stand-in runners of this test noted of `kind` (`$FACTORY_FAKE_PI_LOG`), oldest first.

**`planJobRecords`** · `packages/agent-factory/src/base/job.ts:48-67` · function · ×1 files · ×1 uses

```ts
export function planJobRecords<Event extends Record<string, unknown>>(folder: string, kind: ReturnType<typeof record>)
```

The records of a plan agent's jobs in `<factory home>/<folder>/`: per job id a directory, the id URI-encoded, with
`log.jsonl`, `lock` and `runner.log`. Every append rewrites the empty marker beside it, `<directory>.changed`.

**`rangedReadInput`** · `packages/agent-factory/src/base/util.ts:125-128` · function · ×1 files · ×1 uses

```ts
export function rangedReadInput(tool: string, input: unknown): Record<string, unknown> | null
```

The input of a `read` without a range, ranged from the file start; null for any other call. A range is the only read
pi-rtk-optimizer's compaction leaves whole.

**`readFactoryYaml`** · `packages/agent-factory/src/base/config.ts:335-337` · function · ×1 files · ×1 uses

```ts
export function readFactoryYaml(text: string): FactoryConfig
```

Committed `factory.yaml` text as `readFactoryConfig` reads it. Throws an `Error` starting `factory.yaml:`.

**`releasedDirs`** · `packages/agent-factory/src/base/git.ts:114-129` · function · ×1 files · ×1 uses

```ts
export async function releasedDirs(exec: Exec, repo: string, commit: string, packageDir: string): Promise<string[]>
```

The folders the factory in `packageDir` runs on, as `commit` declares them: its own and those of its `workspace:*`
dependencies, and theirs in turn. Only `.` when the factory is the repository's root.

**`removePlanCheckouts`** · `packages/agent-factory/src/base/dependency-checkouts.ts:53-64` · function · ×1 files · ×1 uses

```ts
export async function removePlanCheckouts(plan: string): Promise<void>
```

Removes every shared checkout of `plan` (git worktree remove in its repository, then the folder).

**`removeReleaseMarks`** · `packages/agent-factory/src/base/release-users.ts:54-56` · function · ×1 files · ×1 uses

```ts
export async function removeReleaseMarks(release: string): Promise<void>
```

Removes the marks folder of a release that is being deleted.

**`removeUntracked`** · `packages/agent-factory/src/base/git.ts:428-430` · function · ×1 files · ×1 uses

```ts
export async function removeUntracked(exec: Exec, root: string): Promise<void>
```

Deletes the untracked files of `root` that are not ignored. Never `-x`: ignored files (caches, deps) stay.

**`runCliChild`** · `packages/agent-factory/src/base/release-call.ts:29-52` · function · ×1 files · ×2 uses

```ts
export async function runCliChild(root: string, action: string, mode: "--tool" | "--call" | "--view", params: Record<string, unknown>, child: CliChild): Promise<object>
```

Runs `<action> - <mode>` of the CLI at `root` with `params` on stdin and answers the JSON object it prints; a CLI
that cannot run or prints none is `failed`, naming its release and the cause. An abort sends SIGINT.

**`runMeasured`** · `packages/agent-factory/src/base/machine-usage.ts:81-121` · function · ×1 files · ×1 uses

```ts
export async function runMeasured(argv: string[], options: MeasuredOptions): Promise<MeasuredResult>
```

**`runnerEnv`** · `packages/agent-factory/src/base/run.ts:63-66` · function · ×1 files · ×1 uses

```ts
export function runnerEnv(env: Record<string, string | undefined>): Record<string, string | undefined>
```

The environment of a detached runner: what `handedOnEnvironment` lets through of the `inheritableEnv` of `env`, without
the booking it is started in, and with the user's agent dir (`withUserAgentDir`), as it outlives the session that starts it.

**`saveModels`** · `packages/agent-factory/src/base/models.ts:51-53` · function · ×1 files · ×1 uses

```ts
export async function saveModels(models: string[]): Promise<void>
```

Checks each id (`provider/model`, else `invalid`), drops repeats (first one kept), writes atomically.

**`sharedCommit`** · `packages/agent-factory/src/base/git.ts:313-320` · function · ×1 files · ×2 uses

```ts
export async function sharedCommit(exec: Exec, root: string, one: string, other: string): Promise<string | null>
```

The latest commit both hold; null when their histories share none, as after a rewrite of one.

**`spawnDetached`** · `packages/agent-factory/src/base/spawn.ts:212-228` · function · ×1 files · ×1 uses

```ts
export async function spawnDetached(command: string[], env: RunnerEnv, logPath: string, cwd: string, slice: RunnerSlice = AGENTS_SLICE): Promise<number | undefined>
```

Starts `command` (through `runnerSpawn`) detached in `cwd` with `env`, output appended to `logPath`. Resolves with its
pid. A scoped spawn that fails before it execs the runner (`scopeFails`) is replaced by the plain one. In a read-only
view the runner starts outside it; one that cannot throws.

**`sweepReleaseUsers`** · `packages/agent-factory/src/base/release-users.ts:45-51` · function · ×1 files · ×1 uses

```ts
export async function sweepReleaseUsers(): Promise<Set<string>>
```

The releases a living process marked, after deleting every mark of a dead one.

**`targetMergeBase`** · `packages/agent-factory/src/base/git.ts:367-373` · function · ×1 files · ×1 uses

```ts
export async function targetMergeBase(exec: Exec, root: string, task: TaskBaseInput, head = "HEAD"): Promise<string>
```

What `head` and its target are merged from, a commit or a tree: their merge base, with the changes of a stack commit
in `head`'s history on top, the target's lines where both conflict. Against it the stack's changes are no change of
the branch, so only what the target itself holds of them stays.

**`taskGit`** · `packages/agent-factory/src/base/git.ts:284-295` · function · ×1 files · ×1 uses

```ts
export async function taskGit(exec: Exec, cwd: string, target: string): Promise<TaskGit>
```

The task's git identity. Throws when `cwd` is not the root of a linked git worktree on a branch with at least one
commit, or the branch it merges into (`target`, `settings.branch`) does not exist. A task never runs in the
repository's main checkout: that tree is the user's.

**`timeoutText`** · `packages/agent-factory/src/base/run.ts:111-113` · function · ×1 files · ×1 uses

```ts
export function timeoutText({ what, ms }: Timeout): string
```

**`toolFailureLog`** · `packages/agent-factory/src/base/run-facts.ts:184-186` · function · ×1 files · ×1 uses

```ts
export function toolFailureLog(store: string | null)
```

The tool failures of the plan store `store`, or with null of the factory home.

**`usageBetween`** · `packages/agent-factory/src/base/control-group.ts:104-112` · function · ×1 files · ×1 uses

```ts
export function usageBetween(first: MachineUsage, last: MachineUsage): MachineUsage
```

What one group used between two readings of it.
- A peak is known only when the group's peak rose in between, else null: never an overestimate

**`utcDay`** · `packages/agent-factory/src/base/run-facts.ts:167` · constant · ×1 files · ×1 uses

```ts
export const utcDay
```

**`viewEngine`** · `packages/agent-factory/src/base/engine.ts:71-75` · function · ×1 files · ×1 uses

```ts
export async function viewEngine(): Promise<Engine | null>
```

The engine for a view, which neither logs, waits for a service nor retries a configured one that just failed.

**`writeStore`** · `packages/agent-factory/src/base/store-test-kit.ts:52-64` · function · ×1 files · ×1 uses

```ts
export function writeStore(root: string, store: string, data: StoreSeed): void
```
