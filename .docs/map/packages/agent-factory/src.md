# `packages/agent-factory/src`

Source of the agent factory, which has coding agents build changes in the background, checks them and merges them.

People, supervising agent sessions and other apps hand work to the factory and get back checked, merged changes. Work comes in three sizes: a task is one agent's change on its own branch, a wave is a group of tasks that is reviewed and lands together, and a plan is a set of specifications built as waves, in parallel unless one builds on another, that lands as a whole. Agents outside the factory can also get a workspace, a long-lived branch and folder of their own that lands through the same merge step. The files at the top level are the ways in, the published answer types with generated samples of them (the samples of the exports for programs, `figures.export`, `reviews.findings` and `reviews.texts`, also as JSON files for readers outside TypeScript), the texts clients show about a task's messages, a wave's orchestrator, its reviews and a plan's stage (`detail-text.ts`), the release script and the test setup. Clients take the answer types from `answers.ts`; those that have a schema are written in `answer-schemas.ts`, from which `scripts/sync-factory-answers.sh` generates the types in `generated-answers.ts` that `answers.ts` re-exports, and the backend's Python models.

A command enters through the shell (`cli.ts`), an import by a caller in the same process (`core.ts`) or a tool call of an agent thread (`agent-call.ts`). The first two run it, except `factory slot` and `factory borrow`, through the table of commands in `actions/`, which checks the parameters and hands over to the directory that does the work, mostly `task/`, `wave/`, `plan/` or `workspace/`; a thread's call runs a tool from the tables of its role instead, and its `factory` tool goes back through the shell command. Where an agent session sees its workspace read-only, an action of the shell command and a thread's tool call run themselves again outside that view, while the commands an agent hands to `factory slot` or `factory borrow` stay inside. Long work goes on in detached background processes, whose coding agents work in folders leased from `pool/`. Plans, waves and workspaces each collect their work on a branch of their own; `central-worktree/` holds what these branches share: creating them, bringing a moved target into them and landing them, through the merge step in `task/` that moves the target branch. `wave-graph/` holds the pure rules of links, by which one specification needs the result of another. Progress lives in logs and records on disk, not in a process, so work whose process died can be repeated, picked up or reported as blocked. `notify/` works out what the session that started the work must be told, or for a plan's wave that names no session every supervising session of its repository; the factory's plugin in `pi/` delivers it, or the factory's tool server in `agents/` when the supervisor is a thread of an agent engine.

## Boundaries

- Programs outside the factory run actions through the `factory` command and take the answer types from `answers.ts`, which imports only `generated-answers.ts`, so a client type-checks it without Bun, node or Pi types; `core.ts` is for callers in the same process
- Removing or retyping a key path of a versioned answer requires a raised version of that answer
- The directories form tiers, and a module imports only its own tier or a lower one (`area-order.test.ts`)
- `wave-graph/` and `central-worktree/` never import each other
- The machine runs the promoted release, not this source: a landed change takes effect only after a promotion

## Where to change

- Add or change a factory command: `packages/agent-factory/src/actions`
- Change the data other apps read from the factory (rerun `scripts/sync-factory-answers.sh` after it): `packages/agent-factory/src/answer-schemas.ts`, `packages/agent-factory/src/answers.ts`, `packages/agent-factory/src/views`
- Change what is checked before or after a merge: `packages/agent-factory/src/task`
- Change how the branches of plans, waves and workspaces follow their target or land: `packages/agent-factory/src/central-worktree`, `packages/agent-factory/src/plan`, `packages/agent-factory/src/wave`, `packages/agent-factory/src/workspace`
- Change which tools or prompts an agent role gets: `packages/agent-factory/src/agents`, `packages/agent-factory/src/pi`
- Change how a new factory version is put into use or rolled back: `packages/agent-factory/src/release.ts`, `packages/agent-factory/src/wave`

## Parent

- [`packages/agent-factory/`](../agent-factory.md)

## Contents

| Name                                                                | Description |
| ------------------------------------------------------------------- | --- |
| [`actions/`](src/actions.md)                                        | Defines the agent factory's commands and the tools through which agents call them and do their work. |
| [`agents/`](src/agents.md)                                          | Prepares, runs and records the factory's agents: their prompts, tools and scouts, and what each one cost. |
| [`base/`](src/base.md)                                              | Shared groundwork of the whole factory: running commands, git, locks, background processes, settings and stored facts. |
| [`central-worktree/`](src/central-worktree.md)                      | ? |
| [`notify/`](src/notify.md)                                          | Decides what news of background factory work each supervising session is told, and claims the pool messages sent to it. |
| [`pi/`](src/pi.md)                                                  | Connects the agent factory to Pi, the coding agent it runs on: the tools, hooks and terminal views of its sessions. |
| [`plan/`](src/plan.md)                                              | Carries a plan from its brainstorm through approval and building to landing on the repository's target branch. |
| [`pool/`](src/pool.md)                                              | Shares the machine's limited resources among factory agents: work folders, cores for test and gate runs, running apps. |
| [`scenarios/`](src/scenarios.md)                                    | Test support for running the whole agent factory end to end with real git and Pi, and the language model faked. |
| [`stats/`](src/stats.md)                                            | Measures the factory's work: cost, time, machine use and failures per role, task and plan, as statistics and reports. |
| [`task/`](src/task.md)                                              | Carries one factory task from launch through its agent's work, checks and review to the merge into its target branch. |
| [`views/`](src/views.md)                                            | Turns the factory's recorded state into what people and agents see: answers, cards, the work tree and agents table. |
| [`wave-graph/`](src/wave-graph.md)                                  | Decides, on values alone, how goals of the factory's plans wait for each other through links and why a wave waits. |
| [`wave/`](src/wave.md)                                              | Runs waves: groups of coding tasks that share one central branch and are planned, built, reviewed and landed together. |
| [`workspace/`](src/workspace.md)                                    | Gives agents outside the factory a long-lived branch and folder, keeps it current, reviews it and lands it. |
| [`agent-call.ts`](src/agent-call.ts.md)                             | Command that runs one factory tool call for an agent thread, in a process of its own, and prints the result. |
| [`answer-samples.ts`](src/answer-samples.ts.md)                     | Generated sample answers of the factory's published read actions, type-checked against the answer contract. |
| [`answer-schemas.ts`](src/answer-schemas.ts.md)                     | The factory's answers as schemas, one per answer shape: the factory's own code uses their `Static` type.… |
| [`answer-shapes.json`](src/answer-shapes.json.md)                   | Committed JSON shape of each versioned answer the factory publishes to clients, to notice breaking changes. |
| [`answers.ts`](src/answers.ts.md)                                   | Defines the data types of the factory's published answers: tasks, waves, plans, brainstorms, scouts, releases and more |
| [`cli.ts`](src/cli.ts.md)                                           | The `factory` command: runs any factory action from the shell and answers as text or JSON. |
| [`core.ts`](src/core.ts.md)                                         | The factory's public programming interface: the package's main export, for running factory actions from code. |
| [`detail-text.ts`](src/detail-text.ts.md)                           | `agent-factory/detail-text`: the markdown a person reads about a task's messages, a wave's orchestrator, its reviews… |
| [`figures-export-sample.json`](src/figures-export-sample.json.md)   | ? |
| [`generated-answers.ts`](src/generated-answers.ts.md)               | Generated by scripts/sync-factory-answers.sh from packages/agent-factory/src/answer-schemas.ts: do not edit, rerun the… |
| [`release.ts`](src/release.ts.md)                                   | Promotes, rolls back and reports releases: which built version of the factory this machine actually runs. |
| [`review-findings-sample.json`](src/review-findings-sample.json.md) | ? |
| [`review-texts-sample.json`](src/review-texts-sample.json.md)       | ? |
| [`test-preload.ts`](src/test-preload.ts.md)                         | Test setup loaded before every test file of the factory: keeps tests off the machine's real factory. |

## Entry points

- [`packages/agent-factory/src/agent-call.ts`](src/agent-call.ts.md) — One factory tool call of an engine thread, started by the tool server
- [`packages/agent-factory/src/cli.ts`](src/cli.ts.md) — The `factory` command line
- [`packages/agent-factory/src/release.ts`](src/release.ts.md) — Release script: `bun src/release.ts promote | rollback | status <repo>`

## Imports from

- [`packages/harness-bridge/src/pi/`](../harness-bridge/src/pi.md)

## Imported by

- [`factory/`](../../factory.md)
- [`packages/agent-factory/scripts/`](scripts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AgentSession`](src/agents/agent-contexts.ts.md#interface-AgentSession) | type | ×2 | ×3 | An agent's Pi session: its folder and session id. | `packages/agent-factory/src/agents/agent-contexts.ts:32` |
| [`TaskRecord`](src/task/tasks.ts.md#interface-TaskRecord) | interface | ×2 | ×3 |  | `packages/agent-factory/src/task/tasks.ts:29-62` |
| [`factoryHome`](src/base/home.ts.md#interface-factoryHome) | function | ×2 | ×2 | The folder of the factory's machine state, its links followed: a session harness-bridge launched has an agent dir of… | `packages/agent-factory/src/base/home.ts:21-24` |
| [`readWave`](src/wave/wave-store.ts.md#interface-readWave) | function | ×2 | ×2 | The wave's file. A missing wave is a `not_found` `FactoryError`; one whose log cannot be folded an `UnreadableWave`. | `packages/agent-factory/src/wave/wave-store.ts:319-322` |
| [`waveFinal`](src/wave/wave-record.ts.md#interface-waveFinal) | constant | ×2 | ×3 |  | `packages/agent-factory/src/wave/wave-record.ts:78` |
| [`writeTask`](src/task/tasks.ts.md#interface-writeTask) | function | ×2 | ×2 |  | `packages/agent-factory/src/task/tasks.ts:162-164` |
| [`AgentLaunch`](src/answers.ts.md#interface-AgentLaunch) | interface | ×1 | ×2 | One agent launch as recorded: the tier picked, the model id that tier resolved to then, the thinking level passed. | `packages/agent-factory/src/answers.ts:41-47` |
| [`AgentRecord`](src/agents/agent-runs.ts.md#interface-AgentRecord) | type | ×1 | ×5 | `handle`: `&lt;type>:&lt;id>` (`contexts.get`'s handle); `at`: the launch, ISO. | `packages/agent-factory/src/agents/agent-runs.ts:29` |
| [`AgentRole`](src/agents/agent-roles.ts.md#interface-AgentRole) | type | ×1 | ×1 |  | `packages/agent-factory/src/agents/agent-roles.ts:299` |
| [`AgentType`](src/answers.ts.md#interface-AgentType) | type | ×1 | ×6 |  | `packages/agent-factory/src/answers.ts:726` |
| [`AnswerShapes`](src/views/view-fixtures.ts.md#interface-AnswerShapes) | type | ×1 | ×1 | The shape file `answer-shapes.json`: one shape per action. | `packages/agent-factory/src/views/view-fixtures.ts:1006` |
| [`Brainstorm`](src/plan/brainstorm.ts.md#interface-Brainstorm) | type | ×1 | ×1 |  | `packages/agent-factory/src/plan/brainstorm.ts:378-393` |
| [`EntryDraft`](src/task/state.ts.md#interface-EntryDraft) | type | ×1 | ×1 |  | `packages/agent-factory/src/task/state.ts:218` |
| [`FactoryError`](src/base/util.ts.md#interface-FactoryError) | class | ×1 | ×1 | One sentence with a code (`core.ts` names them). | `packages/agent-factory/src/base/util.ts:41-50` |
| [`HandOverCounts`](src/answers.ts.md#interface-HandOverCounts) | type | ×1 | ×6 | The hand-overs of one role on one path (contract hand-over-figures); null: the stored data cannot tell. | `packages/agent-factory/src/answers.ts:907-919` |
| [`HandOverFact`](src/base/run-facts.ts.md#interface-HandOverFact) | type | ×1 | ×6 | How one opened turn's hand-over ended (contract hand-over-build). | `packages/agent-factory/src/base/run-facts.ts:92-105` |
| [`InsightWave`](src/stats/insights.ts.md#interface-InsightWave) | type | ×1 | ×3 | One wave as the core reads it. `began`/`ended` ISO, `ended` null while it runs; `titles`: its tasks' titles by key. | `packages/agent-factory/src/stats/insights.ts:44-64` |
| [`JudgedReview`](src/wave/wave-record.ts.md#interface-JudgedReview) | type | ×1 | ×5 | A review as the fold holds it. `findings`: all open after it, those carried over from the review before included.… | `packages/agent-factory/src/wave/wave-record.ts:104` |
| [`NewWaveEvent`](src/wave/wave-record.ts.md#interface-NewWaveEvent) | type | ×1 | ×3 | An event to append; `at` defaults to now. | `packages/agent-factory/src/wave/wave-record.ts:278` |
| [`PiEvent`](src/base/pi-events.ts.md#interface-PiEvent) | type | ×1 | ×1 | One object of an agent's event stream. | `packages/agent-factory/src/base/pi-events.ts:9` |
| [`PlanSpecification`](src/answers.ts.md#interface-PlanSpecification) | interface | ×1 | ×1 | One brainstorm specification of the plan, as stored on its record; ids `specification-&lt;n>`. | `packages/agent-factory/src/answers.ts:674-685` |
| [`RunFacts`](src/base/run-facts.ts.md#interface-RunFacts) | type | ×1 | ×3 |  | `packages/agent-factory/src/base/run-facts.ts:117-135` |
| [`State`](src/answers.ts.md#interface-State) | type | ×1 | ×1 | `waiting_answer`: the coder asked the supervisor (`factory-question`); the next message answers it. `reviewing`: a task… | `packages/agent-factory/src/answers.ts:28` |
| [`TASK_ROLES`](src/answers.ts.md#interface-TASK_ROLES) | constant | ×1 | ×1 | Which system prompt a task's agent starts with; absent: coder. | `packages/agent-factory/src/answers.ts:202` |
| [`TimeWindow`](src/base/run-facts.ts.md#interface-TimeWindow) | type | ×1 | ×10 | ISO times; `from` belongs to it, `to` does not. | `packages/agent-factory/src/base/run-facts.ts:138` |
| [`Usage`](src/answers.ts.md#interface-Usage) | type | ×1 | ×2 | Tokens and cost (dollars) of model calls; `input` is uncached input tokens. | `packages/agent-factory/src/answers.ts:219` |
| [`WaveFile`](src/wave/wave-record.ts.md#interface-WaveFile) | interface | ×1 | ×7 |  | `packages/agent-factory/src/wave/wave-record.ts:286-288` |
| [`WaveReview`](src/answers.ts.md#interface-WaveReview) | type | ×1 | ×1 |  | `packages/agent-factory/src/answers.ts:492-510` |
| [`WaveTaskEntry`](src/wave/wave-record.ts.md#interface-WaveTaskEntry) | type | ×1 | ×1 | A task spec as the `tasks` event stores it, its body (`TaskBody`) flat on it. `key` unique in the wave,… | `packages/agent-factory/src/wave/wave-record.ts:35` |
| [`WaveView`](src/answers.ts.md#interface-WaveView) | interface | ×1 | ×3 | A wave as every client sees it (the contract's shape); the core builds it from the fold and the tasks. | `packages/agent-factory/src/answers.ts:548-605` |
| [`agentEngine`](src/base/engine.ts.md#interface-agentEngine) | function | ×1 | ×1 | The engine an agent runs on. | `packages/agent-factory/src/base/engine.ts:38-48` |
| [`answerSamples`](src/views/view-fixtures.ts.md#interface-answerSamples) | function | ×1 | ×1 | One full answer of each published action, and a slim `brainstorm.get`, over one fixture brainstorm, plan, waves and… | `packages/agent-factory/src/views/view-fixtures.ts:985-1001` |
| [`appendPlanEvent`](src/plan/plan-state.ts.md#interface-appendPlanEvent) | function | ×1 | ×1 | Appends one event under the log's lock; the Log steps its kept fold with it. `event` may be a function of the current… | `packages/agent-factory/src/plan/plan-state.ts:75-87` |
| [`appendWaveEvents`](src/wave/wave-store.ts.md#interface-appendWaveEvents) | function | ×1 | ×1 | Appends events to an existing wave in one write under its log's lock. `events` may be a function of the wave's fold… | `packages/agent-factory/src/wave/wave-store.ts:279-294` |
| [`closeEngine`](src/base/engine.ts.md#interface-closeEngine) | function | ×1 | ×1 | Ends this process's connection, if it made one; the engine service and its threads stay. | `packages/agent-factory/src/base/engine.ts:73-78` |
| [`cost`](src/agents/metrics.ts.md#interface-cost) | function | ×1 | ×1 | The runs' known costs summed; null when none is known. A run of unknown usage is never summed as 0: `unknownRuns` names… | `packages/agent-factory/src/agents/metrics.ts:78-80` |
| [`create`](src/base/store.ts.md#interface-create) | function | ×1 | ×1 | Creates `store` when missing and declares `dirs` in it; idempotent. | `packages/agent-factory/src/base/store.ts:41-43` |
| [`createWave`](src/wave/wave-store.ts.md#interface-createWave) | function | ×1 | ×1 | Makes a new wave's home with its log holding its declaration and its index entry, then links it from `wavesDir()`.… | `packages/agent-factory/src/wave/wave-store.ts:251-262` |
| [`feedbackFinding`](src/plan/feedback.ts.md#interface-feedbackFinding) | function | ×1 | ×1 | The finding a piece of feedback is stored as. It has no evidence, so only `importFindings` takes it. | `packages/agent-factory/src/plan/feedback.ts:38-44` |
| [`findBrainstorm`](src/plan/brainstorm.ts.md#interface-findBrainstorm) | function | ×1 | ×1 | The brainstorm of `repo`, or null when it has no brainstorm store. | `packages/agent-factory/src/plan/brainstorm.ts:489-491` |
| [`fiveNumbers`](src/agents/metrics.ts.md#interface-fiveNumbers) | function | ×1 | ×1 | Min, quartiles (`quantile`) and max of `values`; null for none. | `packages/agent-factory/src/agents/metrics.ts:174-178` |
| [`handLockFile`](src/base/lock.ts.md#interface-handLockFile) | re-export | ×1 | ×1 |  | `packages/agent-factory/src/base/lock.ts:20` |
| [`handOversOf`](src/stats/insights-hand-overs.ts.md#interface-handOversOf) | function | ×1 | ×1 | The counts of the scope's turns; a turn of an agent that works for no wave belongs to the scope of all waves alone. | `packages/agent-factory/src/stats/insights-hand-overs.ts:6-11` |
| [`ifMissing`](src/base/util.ts.md#interface-ifMissing) | re-export | ×1 | ×1 |  | `packages/agent-factory/src/base/util.ts:16` |
| [`insightWaveOf`](src/stats/insights.ts.md#interface-insightWaveOf) | function | ×1 | ×1 | The wave from its kept record, else computed now from `look` (read here when the caller has none). | `packages/agent-factory/src/stats/insights.ts:184-205` |
| [`isBusy`](src/base/util.ts.md#interface-isBusy) | re-export | ×1 | ×1 |  | `packages/agent-factory/src/base/util.ts:16` |
| [`known`](src/agents/metrics.ts.md#interface-known) | function | ×1 | ×1 |  | `packages/agent-factory/src/agents/metrics.ts:169-171` |
| [`listTasks`](src/task/tasks.ts.md#interface-listTasks) | function | ×1 | ×1 | Every task, oldest first; only those of `repo` when given. Reads every record: with the ids known, use `tasksWithIds`,… | `packages/agent-factory/src/task/tasks.ts:216-219` |
| [`listWaves`](src/wave/wave-store.ts.md#interface-listWaves) | function | ×1 | ×1 | The waves `filter` chooses (`WaveFilter`), oldest first; waves declared in the same millisecond by id (stable, not… | `packages/agent-factory/src/wave/wave-store.ts:336-338` |
| [`lockFile`](src/base/lock.ts.md#interface-lockFile) | re-export | ×1 | ×1 |  | `packages/agent-factory/src/base/lock.ts:20` |
| [`lockTask`](src/task/tasks.ts.md#interface-lockTask) | function | ×1 | ×1 | Takes the task's lock for this process. Throws a `busy` FactoryError of one sentence while a live process holds it. | `packages/agent-factory/src/task/tasks.ts:269-271` |
| [`memoryStoreRoot`](src/base/store.ts.md#interface-memoryStoreRoot) | function | ×1 | ×2 | Where memory-store keeps its stores: `MEMORY_STORE_ROOT`, else `~/.pi/memory_store`. | `packages/agent-factory/src/base/store.ts:19-21` |
| [`nonEmpty`](src/base/util.ts.md#interface-nonEmpty) | function | ×1 | ×1 |  | `packages/agent-factory/src/base/util.ts:211-213` |
| [`openBrainstorm`](src/plan/brainstorm.ts.md#interface-openBrainstorm) | function | ×1 | ×1 | The brainstorm of `repo` (its primary checkout), its store created when missing; with `origin`, each add is stamped as… | `packages/agent-factory/src/plan/brainstorm.ts:481-486` |
| [`planChat`](src/plan/report-finding.ts.md#interface-planChat) | function | ×1 | ×1 | The chat the plan of the store `plan` came from; undefined when the store is no plan or its records name none. | `packages/agent-factory/src/plan/report-finding.ts:149-155` |
| [`readJsonl`](src/base/util.ts.md#interface-readJsonl) | function | ×1 | ×1 | `jsonLines` of the file `path`; none when it does not exist. | `packages/agent-factory/src/base/util.ts:170-172` |
| [`readRunFacts`](src/base/run-facts.ts.md#interface-readRunFacts) | function | ×1 | ×1 | The recorded facts of one wave (plus the spec inputs of the plan its `wave` fact names, and its sessions' context… | `packages/agent-factory/src/base/run-facts.ts:404-420` |
| [`regeneratedShapes`](src/views/view-fixtures.ts.md#interface-regeneratedShapes) | function | ×1 | ×1 | The shape file after regenerating it from the samples' shapes (contract `answer-version`): | `packages/agent-factory/src/views/view-fixtures.ts:1037-1045` |
| [`registerRepo`](src/base/home.ts.md#interface-registerRepo) | function | ×1 | ×1 | Registers `repo` (a primary checkout): its registration file, empty. | `packages/agent-factory/src/base/home.ts:83-85` |
| [`repoDirName`](src/base/home.ts.md#interface-repoDirName) | function | ×1 | ×1 | Pi's directory name of a path (`/a/b` -> `--a-b--`): one sessions folder per repository, as genai-host names it. | `packages/agent-factory/src/base/home.ts:69-71` |
| [`roundsOf`](src/stats/insights-specs.ts.md#interface-roundsOf) | function | ×1 | ×1 | The task's rounds from its coder or documenter row; 0 without one. | `packages/agent-factory/src/stats/insights-specs.ts:45-49` |
| [`sampleShapes`](src/views/view-fixtures.ts.md#interface-sampleShapes) | function | ×1 | ×1 | The shape of each published sample, as JSON carries it; a `workspaces.get` view carries no version of its own. | `packages/agent-factory/src/views/view-fixtures.ts:1025-1029` |
| [`sessionFile`](src/agents/agent-runs.ts.md#interface-sessionFile) | function | ×1 | ×1 | The session's file `&lt;time>_&lt;id>.jsonl` in its dir, null before it exists. | `packages/agent-factory/src/agents/agent-runs.ts:84-87` |
| [`sessionRecords`](src/agents/agent-runs.ts.md#interface-sessionRecords) | function | ×1 | ×1 | The first record of each distinct session, in order: a rerun or follow-up appends a record of the same session. | `packages/agent-factory/src/agents/agent-runs.ts:51-58` |
| [`sessionThreads`](src/agents/agent-runs.ts.md#interface-sessionThreads) | function | ×1 | ×1 | Every engine thread of the session, oldest first; none when it has none. | `packages/agent-factory/src/agents/agent-runs.ts:149-151` |
| [`specificationMarkdown`](src/plan/plan-store.ts.md#interface-specificationMarkdown) | function | ×1 | ×1 | What was asked of one specification as markdown, a wave's `goal`: its heading, its own id as `From`, then Today,… | `packages/agent-factory/src/plan/plan-store.ts:117-121` |
| [`sumAll`](src/agents/metrics.ts.md#interface-sumAll) | function | ×1 | ×1 | The sum, null as soon as one value is unknown: a mean over it must not leave a member out. | `packages/agent-factory/src/agents/metrics.ts:68-70` |
| [`sumKnown`](src/agents/metrics.ts.md#interface-sumKnown) | function | ×1 | ×1 | The sum of the known values; null when none is known. | `packages/agent-factory/src/agents/metrics.ts:62-65` |
| [`taskLockPath`](src/task/tasks.ts.md#interface-taskLockPath) | function | ×1 | ×1 |  | `packages/agent-factory/src/task/tasks.ts:114-116` |
| [`tasksWithIds`](src/task/tasks.ts.md#interface-tasksWithIds) | function | ×1 | ×1 | The records of the tasks `ids` by id, oldest first, reading no other; a missing or invalid one is left out. | `packages/agent-factory/src/task/tasks.ts:222-224` |
| [`transcriptItems`](src/agents/thread-transcript.ts.md#interface-transcriptItems) | function | ×1 | ×1 | The thread's transcript items after the first `skip`, oldest first, over all their pages. | `packages/agent-factory/src/agents/thread-transcript.ts:51-59` |
| [`unknownRuns`](src/agents/metrics.ts.md#interface-unknownRuns) | function | ×1 | ×1 | The runs whose usage is unknown, named. | `packages/agent-factory/src/agents/metrics.ts:83-85` |
| [`unlockFile`](src/base/lock.ts.md#interface-unlockFile) | re-export | ×1 | ×1 |  | `packages/agent-factory/src/base/lock.ts:20` |
| [`waveLockPath`](src/base/home.ts.md#interface-waveLockPath) | function | ×1 | ×1 | The wave runner's lock: whoever holds it is the wave's one runner. | `packages/agent-factory/src/base/home.ts:64-66` |
| [`waveLockPath`](src/base/home.ts.md#interface-waveLockPath) | re-export | ×1 | ×1 | from packages/agent-factory/src/base/home.ts | `packages/agent-factory/src/wave/wave-store.ts:52` |
| [`writeTaskStart`](src/task/tasks.ts.md#interface-writeTaskStart) | function | ×1 | ×1 | Stores the `/factory start ...` command of a new task; call it before its first `writeTask`: no record exists without… | `packages/agent-factory/src/task/tasks.ts:191-193` |

**`AgentSession`** · `packages/agent-factory/src/agents/agent-contexts.ts:32` · type · ×2 files · ×3 uses

```ts
export type AgentSession
```

An agent's Pi session: its folder and session id.

**`TaskRecord`** · `packages/agent-factory/src/task/tasks.ts:29-62` · interface · ×2 files · ×3 uses

```ts
export interface TaskRecord
```

**`factoryHome`** · `packages/agent-factory/src/base/home.ts:21-24` · function · ×2 files · ×2 uses

```ts
export function factoryHome(): string
```

The folder of the factory's machine state, its links followed: a session harness-bridge launched has an agent dir of
its own whose `factory` links to the user's, and below that long path a socket exceeds the unix limit.

**`readWave`** · `packages/agent-factory/src/wave/wave-store.ts:319-322` · function · ×2 files · ×2 uses

```ts
export async function readWave(id: string): Promise<WaveFile>
```

The wave's file. A missing wave is a `not_found` `FactoryError`; one whose log cannot be folded an `UnreadableWave`.

**`waveFinal`** · `packages/agent-factory/src/wave/wave-record.ts:78` · constant · ×2 files · ×3 uses

```ts
export const waveFinal
```

**`writeTask`** · `packages/agent-factory/src/task/tasks.ts:162-164` · function · ×2 files · ×2 uses

```ts
export async function writeTask(record: TaskRecord): Promise<void>
```

**`AgentLaunch`** · `packages/agent-factory/src/answers.ts:41-47` · interface · ×1 files · ×2 uses

```ts
export interface AgentLaunch
```

One agent launch as recorded: the tier picked, the model id that tier resolved to then, the thinking level passed.

**`AgentRecord`** · `packages/agent-factory/src/agents/agent-runs.ts:29` · type · ×1 files · ×5 uses

```ts
export type AgentRecord
```

`handle`: `<type>:<id>` (`contexts.get`'s handle); `at`: the launch, ISO.

**`AgentRole`** · `packages/agent-factory/src/agents/agent-roles.ts:299` · type · ×1 files · ×1 uses

```ts
export type AgentRole
```

**`AgentType`** · `packages/agent-factory/src/answers.ts:726` · type · ×1 files · ×6 uses

```ts
export type AgentType
```

**`AnswerShapes`** · `packages/agent-factory/src/views/view-fixtures.ts:1006` · type · ×1 files · ×1 uses

```ts
export type AnswerShapes
```

The shape file `answer-shapes.json`: one shape per action.

**`Brainstorm`** · `packages/agent-factory/src/plan/brainstorm.ts:378-393` · type · ×1 files · ×1 uses

```ts
export type Brainstorm
```

**`EntryDraft`** · `packages/agent-factory/src/task/state.ts:218` · type · ×1 files · ×1 uses

```ts
export type EntryDraft
```

**`FactoryError`** · `packages/agent-factory/src/base/util.ts:41-50` · class · ×1 files · ×1 uses

```ts
export class FactoryError extends Error
```

One sentence with a code (`core.ts` names them).

**`HandOverCounts`** · `packages/agent-factory/src/answers.ts:907-919` · type · ×1 files · ×6 uses

```ts
export type HandOverCounts
```

The hand-overs of one role on one path (contract hand-over-figures); null: the stored data cannot tell.

**`HandOverFact`** · `packages/agent-factory/src/base/run-facts.ts:92-105` · type · ×1 files · ×6 uses

```ts
export type HandOverFact
```

How one opened turn's hand-over ended (contract hand-over-build).

**`InsightWave`** · `packages/agent-factory/src/stats/insights.ts:44-64` · type · ×1 files · ×3 uses

```ts
export type InsightWave
```

One wave as the core reads it. `began`/`ended` ISO, `ended` null while it runs; `titles`: its tasks' titles by key.

**`JudgedReview`** · `packages/agent-factory/src/wave/wave-record.ts:104` · type · ×1 files · ×5 uses

```ts
export type JudgedReview
```

A review as the fold holds it. `findings`: all open after it, those carried over from the review before included.
`answers`: how whoever fixes answered the earlier findings it was given; `earlier`: what the reviewer said of them.
Both absent when it was given none and in an event of an older release.
`ruled`: the wave's orchestrator had its turn on the review's disputed findings (`finding_ruling`), `at` its end.

**`NewWaveEvent`** · `packages/agent-factory/src/wave/wave-record.ts:278` · type · ×1 files · ×3 uses

```ts
export type NewWaveEvent
```

An event to append; `at` defaults to now.

**`PiEvent`** · `packages/agent-factory/src/base/pi-events.ts:9` · type · ×1 files · ×1 uses

```ts
export type PiEvent
```

One object of an agent's event stream.

**`PlanSpecification`** · `packages/agent-factory/src/answers.ts:674-685` · interface · ×1 files · ×1 uses

```ts
export interface PlanSpecification
```

One brainstorm specification of the plan, as stored on its record; ids `specification-<n>`.

**`RunFacts`** · `packages/agent-factory/src/base/run-facts.ts:117-135` · type · ×1 files · ×3 uses

```ts
export type RunFacts
```

**`State`** · `packages/agent-factory/src/answers.ts:28` · type · ×1 files · ×1 uses

```ts
export type State
```

`waiting_answer`: the coder asked the supervisor (`factory-question`); the next message answers it. `reviewing`: a
task of a wave passed its gates and waits for the wave's reviewer (`review-each.ts`), whose
verdict comes as `/factory reviewed`.

**`TASK_ROLES`** · `packages/agent-factory/src/answers.ts:202` · constant · ×1 files · ×1 uses

```ts
export const TASK_ROLES
```

Which system prompt a task's agent starts with; absent: coder.

**`TimeWindow`** · `packages/agent-factory/src/base/run-facts.ts:138` · type · ×1 files · ×10 uses

```ts
export type TimeWindow
```

ISO times; `from` belongs to it, `to` does not.

**`Usage`** · `packages/agent-factory/src/answers.ts:219` · type · ×1 files · ×2 uses

```ts
export type Usage
```

Tokens and cost (dollars) of model calls; `input` is uncached input tokens.

**`WaveFile`** · `packages/agent-factory/src/wave/wave-record.ts:286-288` · interface · ×1 files · ×7 uses

```ts
export interface WaveFile extends FoldedWave
```

**`WaveReview`** · `packages/agent-factory/src/answers.ts:492-510` · type · ×1 files · ×1 uses

```ts
export type WaveReview
```

**`WaveTaskEntry`** · `packages/agent-factory/src/wave/wave-record.ts:35` · type · ×1 files · ×1 uses

```ts
export type WaveTaskEntry
```

A task spec as the `tasks` event stores it, its body (`TaskBody`) flat on it. `key` unique in the wave,
`[A-Za-z0-9._-]+`; `after` = keys of the same wave; `model`: which tier this task's coder runs on, absent: the last
of the wave's `roles.coder`, resolved against the wave's stored settings when the task starts. `id`: the task's id,
given when it is declared and taken by its launch. `review`: the wave's reviewer judges this task before it merges;
absent: only the wave's final review sees its change.

**`WaveView`** · `packages/agent-factory/src/answers.ts:548-605` · interface · ×1 files · ×3 uses

```ts
export interface WaveView extends Omit<WaveDeclaration, "overrides" | "after" | "isQueued" | "base" | "contracts">
```

A wave as every client sees it (the contract's shape); the core builds it from the fold and the tasks.

**`agentEngine`** · `packages/agent-factory/src/base/engine.ts:38-48` · function · ×1 files · ×1 uses

```ts
export async function agentEngine(log: (line: string) => void): Promise<Engine>
```

The engine an agent runs on.

**`answerSamples`** · `packages/agent-factory/src/views/view-fixtures.ts:985-1001` · function · ×1 files · ×1 uses

```ts
export function answerSamples(): AnswerSamples
```

One full answer of each published action, and a slim `brainstorm.get`, over one fixture brainstorm, plan, waves and workspaces.

**`appendPlanEvent`** · `packages/agent-factory/src/plan/plan-state.ts:75-87` · function · ×1 files · ×1 uses

```ts
export async function appendPlanEvent(store: string, event: NewPlanEvent | ((state: PlanState | null) => Promise<NewPlanEvent | null>)): Promise<PlanState | null>
```

Appends one event under the log's lock; the Log steps its kept fold with it. `event` may be a function of the
current state (a compare-and-append): null appends nothing. Answers the state after it.

**`appendWaveEvents`** · `packages/agent-factory/src/wave/wave-store.ts:279-294` · function · ×1 files · ×1 uses

```ts
export async function appendWaveEvents(id: string, events: NewWaveEvent[] | ChooseWaveEvents): Promise<WaveEvent[] | null>
```

Appends events to an existing wave in one write under its log's lock. `events` may be a function of the wave's fold
read under that lock (a compare-and-append): it returns the events, or null to append nothing; it may throw. It never
appends to the same wave nor reads it with `readWave`, which may take the lock it runs inside and wait for ever:
`readEvents` answers the wave's events under that lock. Returns the events as written, null when the function returned
null.

**`closeEngine`** · `packages/agent-factory/src/base/engine.ts:73-78` · function · ×1 files · ×1 uses

```ts
export async function closeEngine(): Promise<void>
```

Ends this process's connection, if it made one; the engine service and its threads stay.

**`cost`** · `packages/agent-factory/src/agents/metrics.ts:78-80` · function · ×1 files · ×1 uses

```ts
export function cost(runs: readonly Pick<AgentRun, "usage">[]): number | null
```

The runs' known costs summed; null when none is known. A run of unknown usage is never summed as 0: `unknownRuns` names it.

**`create`** · `packages/agent-factory/src/base/store.ts:41-43` · function · ×1 files · ×1 uses

```ts
export async function create(store: string, dirs: readonly string[]): Promise<void>
```

Creates `store` when missing and declares `dirs` in it; idempotent.

**`createWave`** · `packages/agent-factory/src/wave/wave-store.ts:251-262` · function · ×1 files · ×1 uses

```ts
export async function createWave(declaration: WaveDeclaration): Promise<void>
```

Makes a new wave's home with its log holding its declaration and its index entry, then links it from `wavesDir()`. Throws when the wave exists.

**`feedbackFinding`** · `packages/agent-factory/src/plan/feedback.ts:38-44` · function · ×1 files · ×1 uses

```ts
export function feedbackFinding({ what, cost, suggestion }: Pick<FeedbackParams, "what" | "cost" | "suggestion">): FindingReport
```

The finding a piece of feedback is stored as. It has no evidence, so only `importFindings` takes it.

**`findBrainstorm`** · `packages/agent-factory/src/plan/brainstorm.ts:489-491` · function · ×1 files · ×1 uses

```ts
export function findBrainstorm(repo: string): Brainstorm | null
```

The brainstorm of `repo`, or null when it has no brainstorm store.

**`fiveNumbers`** · `packages/agent-factory/src/agents/metrics.ts:174-178` · function · ×1 files · ×1 uses

```ts
export function fiveNumbers(values: readonly number[]): FiveNumbers | null
```

Min, quartiles (`quantile`) and max of `values`; null for none.

**`handLockFile`** · `packages/agent-factory/src/base/lock.ts:20` · re-export · ×1 files · ×1 uses

**`handOversOf`** · `packages/agent-factory/src/stats/insights-hand-overs.ts:6-11` · function · ×1 files · ×1 uses

```ts
export function handOversOf(waves: readonly { id: string }[], facts: RunFacts, scope: "all" | "wave"): NonNullable<Insights["handOvers"]>
```

The counts of the scope's turns; a turn of an agent that works for no wave belongs to the scope of all waves alone.

**`ifMissing`** · `packages/agent-factory/src/base/util.ts:16` · re-export · ×1 files · ×1 uses

**`insightWaveOf`** · `packages/agent-factory/src/stats/insights.ts:184-205` · function · ×1 files · ×1 uses

```ts
export async function insightWaveOf(file: WaveFile, look?: WaveLook): Promise<InsightWave>
```

The wave from its kept record, else computed now from `look` (read here when the caller has none).

**`isBusy`** · `packages/agent-factory/src/base/util.ts:16` · re-export · ×1 files · ×1 uses

**`known`** · `packages/agent-factory/src/agents/metrics.ts:169-171` · function · ×1 files · ×1 uses

```ts
export function known(values: readonly (number | null)[]): number[]
```

**`listTasks`** · `packages/agent-factory/src/task/tasks.ts:216-219` · function · ×1 files · ×1 uses

```ts
export async function listTasks(repo?: string): Promise<TaskRecord[]>
```

Every task, oldest first; only those of `repo` when given. Reads every record: with the ids known, use `tasksWithIds`, to choose them by origin, wave, repo or tag `indexedTasks`.

**`listWaves`** · `packages/agent-factory/src/wave/wave-store.ts:336-338` · function · ×1 files · ×1 uses

```ts
export async function listWaves(filter: WaveFilter = {}): Promise<WaveFile[]>
```

The waves `filter` chooses (`WaveFilter`), oldest first; waves declared in the same millisecond by id (stable, not
their declaration order), never in the varying order the directories are read in. A wave whose link dangles is left out;
one that cannot be read throws `UnreadableWave`: a caller that decides what is free or gone never misses it.

**`lockFile`** · `packages/agent-factory/src/base/lock.ts:20` · re-export · ×1 files · ×1 uses

**`lockTask`** · `packages/agent-factory/src/task/tasks.ts:269-271` · function · ×1 files · ×1 uses

```ts
export async function lockTask(id: string): Promise<void>
```

Takes the task's lock for this process. Throws a `busy` FactoryError of one sentence while a live process holds it.

**`memoryStoreRoot`** · `packages/agent-factory/src/base/store.ts:19-21` · function · ×1 files · ×2 uses

```ts
export function memoryStoreRoot(): string
```

Where memory-store keeps its stores: `MEMORY_STORE_ROOT`, else `~/.pi/memory_store`.

**`nonEmpty`** · `packages/agent-factory/src/base/util.ts:211-213` · function · ×1 files · ×1 uses

```ts
export function nonEmpty(value: unknown): string | undefined
```

**`openBrainstorm`** · `packages/agent-factory/src/plan/brainstorm.ts:481-486` · function · ×1 files · ×1 uses

```ts
export async function openBrainstorm(repo: string, origin?: string): Promise<Brainstorm>
```

The brainstorm of `repo` (its primary checkout), its store created when missing; with `origin`, each add is stamped as that session's.

**`planChat`** · `packages/agent-factory/src/plan/report-finding.ts:149-155` · function · ×1 files · ×1 uses

```ts
export async function planChat(plan: string): Promise<string | undefined>
```

The chat the plan of the store `plan` came from; undefined when the store is no plan or its records name none.

**`readJsonl`** · `packages/agent-factory/src/base/util.ts:170-172` · function · ×1 files · ×1 uses

```ts
export async function readJsonl<T = Record<string, unknown>>(path: string): Promise<T[]>
```

`jsonLines` of the file `path`; none when it does not exist.

**`readRunFacts`** · `packages/agent-factory/src/base/run-facts.ts:404-420` · function · ×1 files · ×1 uses

```ts
export async function readRunFacts(scope: { wave: string } | "all", options: { samples?: TimeWindow } = {}): Promise<RunFacts>
```

The recorded facts of one wave (plus the spec inputs of the plan its `wave` fact names, and its sessions' context
changes) or of every wave, with the machine samples of `options.samples`.
An empty store answers empty lists; a record file that exists but cannot be read throws.

**`regeneratedShapes`** · `packages/agent-factory/src/views/view-fixtures.ts:1037-1045` · function · ×1 files · ×1 uses

```ts
export function regeneratedShapes(committed: AnswerShapes, fresh: AnswerShapes): AnswerShapes
```

The shape file after regenerating it from the samples' shapes (contract `answer-version`):
- Same version: the committed paths stay as they are, so a removed or retyped path keeps failing the check; new paths are added
- Raised version, or an action not committed yet: the samples' shape replaces the entry
- Lowered version: refused

**`registerRepo`** · `packages/agent-factory/src/base/home.ts:83-85` · function · ×1 files · ×1 uses

```ts
export async function registerRepo(repo: string): Promise<void>
```

Registers `repo` (a primary checkout): its registration file, empty.

**`repoDirName`** · `packages/agent-factory/src/base/home.ts:69-71` · function · ×1 files · ×1 uses

```ts
export function repoDirName(repo: string): string
```

Pi's directory name of a path (`/a/b` -> `--a-b--`): one sessions folder per repository, as genai-host names it.

**`roundsOf`** · `packages/agent-factory/src/stats/insights-specs.ts:45-49` · function · ×1 files · ×1 uses

```ts
export function roundsOf(wave: InsightWave, taskId: string): number
```

The task's rounds from its coder or documenter row; 0 without one.

**`sampleShapes`** · `packages/agent-factory/src/views/view-fixtures.ts:1025-1029` · function · ×1 files · ×1 uses

```ts
export function sampleShapes(samples: AnswerSamples): AnswerShapes
```

The shape of each published sample, as JSON carries it; a `workspaces.get` view carries no version of its own.

**`sessionFile`** · `packages/agent-factory/src/agents/agent-runs.ts:84-87` · function · ×1 files · ×1 uses

```ts
export async function sessionFile(session: AgentSession): Promise<string | null>
```

The session's file `<time>_<id>.jsonl` in its dir, null before it exists.

**`sessionRecords`** · `packages/agent-factory/src/agents/agent-runs.ts:51-58` · function · ×1 files · ×1 uses

```ts
export function sessionRecords(records: readonly AgentRecord[]): AgentRecord[]
```

The first record of each distinct session, in order: a rerun or follow-up appends a record of the same session.

**`sessionThreads`** · `packages/agent-factory/src/agents/agent-runs.ts:149-151` · function · ×1 files · ×1 uses

```ts
export async function sessionThreads(session: AgentSession): Promise<SessionId[]>
```

Every engine thread of the session, oldest first; none when it has none.

**`specificationMarkdown`** · `packages/agent-factory/src/plan/plan-store.ts:117-121` · function · ×1 files · ×1 uses

```ts
export function specificationMarkdown(specification: PlanSpecification): string
```

What was asked of one specification as markdown, a wave's `goal`: its heading, its own id as `From`, then Today,
Requirements and Constraints as bullets, each only with entries.
- The approval compares an open wave's goal with this render: any change of it changes every open wave's goal

**`sumAll`** · `packages/agent-factory/src/agents/metrics.ts:68-70` · function · ×1 files · ×1 uses

```ts
export function sumAll(values: readonly (number | null)[]): number | null
```

The sum, null as soon as one value is unknown: a mean over it must not leave a member out.

**`sumKnown`** · `packages/agent-factory/src/agents/metrics.ts:62-65` · function · ×1 files · ×1 uses

```ts
export function sumKnown(values: readonly (number | null)[]): number | null
```

The sum of the known values; null when none is known.

**`taskLockPath`** · `packages/agent-factory/src/task/tasks.ts:114-116` · function · ×1 files · ×1 uses

```ts
export function taskLockPath(id: string): string
```

**`tasksWithIds`** · `packages/agent-factory/src/task/tasks.ts:222-224` · function · ×1 files · ×1 uses

```ts
export async function tasksWithIds(ids: readonly string[]): Promise<Map<string, TaskRecord>>
```

The records of the tasks `ids` by id, oldest first, reading no other; a missing or invalid one is left out.

**`transcriptItems`** · `packages/agent-factory/src/agents/thread-transcript.ts:51-59` · function · ×1 files · ×1 uses

```ts
export async function transcriptItems(engine: Engine, thread: SessionId, skip = 0): Promise<TranscriptItem[]>
```

The thread's transcript items after the first `skip`, oldest first, over all their pages.

**`unknownRuns`** · `packages/agent-factory/src/agents/metrics.ts:83-85` · function · ×1 files · ×1 uses

```ts
export function unknownRuns(runs: readonly Pick<AgentRun, "id" | "usage">[]): Unknown[]
```

The runs whose usage is unknown, named.

**`unlockFile`** · `packages/agent-factory/src/base/lock.ts:20` · re-export · ×1 files · ×1 uses

**`waveLockPath`** · `packages/agent-factory/src/base/home.ts:64-66` · function · ×1 files · ×1 uses

```ts
export function waveLockPath(id: string): string
```

The wave runner's lock: whoever holds it is the wave's one runner.

**`waveLockPath`** · `packages/agent-factory/src/wave/wave-store.ts:52` · re-export · ×1 files · ×1 uses

Defined in [`packages/agent-factory/src/base/home.ts`](src/base/home.ts.md#interface-waveLockPath)

**`writeTaskStart`** · `packages/agent-factory/src/task/tasks.ts:191-193` · function · ×1 files · ×1 uses

```ts
export async function writeTaskStart(id: string, command: string): Promise<void>
```

Stores the `/factory start ...` command of a new task; call it before its first `writeTask`: no record exists without one.
