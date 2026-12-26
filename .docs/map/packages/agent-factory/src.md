# `packages/agent-factory/src`

Source of the agent factory, which has coding agents build changes in the background, checks them and merges them.

People, supervising agent sessions and other apps hand work to the factory and get back checked, merged changes. Work comes in three sizes: a task is one agent's change on its own branch, a wave is a group of tasks that is reviewed and lands together, and a plan is a set of specifications built as waves, in parallel unless one builds on another, that lands as a whole. Agents outside the factory can also get a workspace, a long-lived branch and folder of their own that lands through the same merge step. The files at the top level are the ways in, the published answer types with samples of them, the texts clients show about tasks, orchestrators and reviews (`detail-text.ts`), the release script and the test setup.

A command enters through the shell (`cli.ts`), a program's import (`core.ts`) or a tool call of an agent thread (`agent-call.ts`). The first two run it, except `factory slot` and `factory borrow`, through the table of commands in `actions/`, which checks the parameters and hands over to the directory that does the work, mostly `task/`, `wave/`, `plan/` or `workspace/`; a thread's call runs a tool from the tables of its role instead, and its `factory` tool goes back through the shell command. Long work goes on in detached background processes, whose coding agents work in folders leased from `pool/`. Plans, waves and workspaces each collect their work on a branch of their own; `central-worktree/` holds what these branches share: creating them, bringing a moved target into them and landing them, through the merge step in `task/` that moves the target branch. `wave-graph/` holds the pure rules of links, by which one specification needs the result of another. Progress lives in logs and records on disk, not in a process, so work whose process died can be repeated, picked up or reported as blocked. `notify/` works out what the session that started the work must be told, or for a plan's wave that names no session every supervising session of its repository; the factory's plugin in `pi/` delivers it, or the factory's tool server in `agents/` when the supervisor is a thread of an agent engine.

## Boundaries

- Programs outside the factory run actions through `core.ts` or the `factory` command and take the answer types from `answers.ts`, which itself imports nothing
- Removing or retyping a field of a versioned answer requires a raised version of that answer
- The machine runs the promoted release, not this source: a landed change takes effect only after a promotion
- `wave-graph/` and `central-worktree/` never import each other

## Where to change

- Add or change a factory command: `packages/agent-factory/src/actions`
- Change the data other apps read from the factory: `packages/agent-factory/src/answers.ts`, `packages/agent-factory/src/views`
- Change what is checked before or after a merge: `packages/agent-factory/src/task`
- Change how the branches of plans, waves and workspaces follow their target or land: `packages/agent-factory/src/central-worktree`, `packages/agent-factory/src/plan`, `packages/agent-factory/src/wave`, `packages/agent-factory/src/workspace`
- Change which tools or prompts an agent role gets: `packages/agent-factory/src/agents`, `packages/agent-factory/src/pi`
- Change how a new factory version is put into use or rolled back: `packages/agent-factory/src/release.ts`, `packages/agent-factory/src/wave`

## Parent

- [`packages/agent-factory/`](../agent-factory.md)

## Contents

| Name                                              | Description |
| ------------------------------------------------- | --- |
| [`actions/`](src/actions.md)                      | Defines the agent factory's commands and the tools through which agents call them and do their work. |
| [`agents/`](src/agents.md)                        | Prepares, runs and records the factory's agents: their prompts, tools and scouts, and what each one cost. |
| [`base/`](src/base.md)                            | Shared groundwork of the whole factory: running commands, git, locks, background processes, settings and stored facts. |
| [`central-worktree/`](src/central-worktree.md)    | ? |
| [`notify/`](src/notify.md)                        | Decides what news of background factory work each supervising session is told, and claims the pool messages sent to it. |
| [`pi/`](src/pi.md)                                | Connects the agent factory to Pi, the coding agent it runs on: the tools, hooks and terminal views of its sessions. |
| [`plan/`](src/plan.md)                            | Carries a plan from its brainstorm through approval and building to landing on the repository's target branch. |
| [`pool/`](src/pool.md)                            | Shares the machine's limited resources among factory agents: work folders, cores for test and gate runs, running apps. |
| [`scenarios/`](src/scenarios.md)                  | Test support for running the whole agent factory end to end with real git and Pi, and the language model faked. |
| [`stats/`](src/stats.md)                          | Measures the factory's work: cost, time, machine use and failures per role, task and plan, as statistics and reports. |
| [`task/`](src/task.md)                            | Carries one factory task from launch through its agent's work, checks and review to the merge into its target branch. |
| [`views/`](src/views.md)                          | Turns the factory's recorded state into what people and agents see: answers, cards, the work tree and agents table. |
| [`wave-graph/`](src/wave-graph.md)                | Decides, on values alone, how goals of the factory's plans wait for each other through links and why a wave waits. |
| [`wave/`](src/wave.md)                            | Runs waves: groups of coding tasks that share one central branch and are planned, built, reviewed and landed together. |
| [`workspace/`](src/workspace.md)                  | Gives agents outside the factory a long-lived branch and folder, keeps it current, reviews it and lands it. |
| [`agent-call.ts`](src/agent-call.ts.md)           | Command that runs one factory tool call for an agent thread, in a process of its own, and prints the result. |
| [`answer-samples.ts`](src/answer-samples.ts.md)   | Generated sample answers of the factory's published read actions, type-checked against the answer contract. |
| [`answer-shapes.json`](src/answer-shapes.json.md) | Committed JSON shape of each versioned answer the factory publishes to clients, to notice breaking changes. |
| [`answers.ts`](src/answers.ts.md)                 | Defines the data types of the factory's published answers: tasks, waves, plans, brainstorms, insights, releases. |
| [`cli.ts`](src/cli.ts.md)                         | The `factory` command: runs any factory action from the shell and answers as text or JSON. |
| [`core.ts`](src/core.ts.md)                       | The factory's public programming interface: the package's main export, for running factory actions from code. |
| [`detail-text.ts`](src/detail-text.ts.md)         | `agent-factory/detail-text`: the markdown a person reads about a task's messages, a wave's orchestrator and its… |
| [`release.ts`](src/release.ts.md)                 | Promotes, rolls back and reports releases: which built version of the factory this machine actually runs. |
| [`test-preload.ts`](src/test-preload.ts.md)       | Test setup loaded before every test file of the factory: keeps tests off the machine's real factory. |

## Entry points

- [`packages/agent-factory/src/agent-call.ts`](src/agent-call.ts.md) — One factory tool call of an engine thread, started by the tool server
- [`packages/agent-factory/src/cli.ts`](src/cli.ts.md) — The `factory` command line
- [`packages/agent-factory/src/release.ts`](src/release.ts.md) — Release script: `bun src/release.ts promote | rollback | status <repo>`

## Imports from

- [`packages/harness-bridge/src/pi/`](../harness-bridge/src/pi.md)

## Imported by

- [`packages/agent-factory/scripts/`](scripts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`readWave`](src/wave/wave-store.ts.md#interface-readWave) | function | ×2 | ×2 | The wave's file. A missing wave is a `not_found` `FactoryError`; one whose log cannot be folded an `UnreadableWave`. | `packages/agent-factory/src/wave/wave-store.ts:316-319` |
| [`AgentRole`](src/agents/agent-roles.ts.md#interface-AgentRole) | type | ×1 | ×1 |  | `packages/agent-factory/src/agents/agent-roles.ts:242` |
| [`AgentSession`](src/agents/agent-contexts.ts.md#interface-AgentSession) | type | ×1 | ×1 | An agent's Pi session: its folder and session id. | `packages/agent-factory/src/agents/agent-contexts.ts:32` |
| [`AnswerShapes`](src/views/view-fixtures.ts.md#interface-AnswerShapes) | type | ×1 | ×1 | The shape file `answer-shapes.json`: one shape per action. | `packages/agent-factory/src/views/view-fixtures.ts:623` |
| [`Brainstorm`](src/plan/brainstorm.ts.md#interface-Brainstorm) | type | ×1 | ×1 |  | `packages/agent-factory/src/plan/brainstorm.ts:370-385` |
| [`FactoryError`](src/base/util.ts.md#interface-FactoryError) | class | ×1 | ×1 | One sentence with a code (`core.ts` names them). | `packages/agent-factory/src/base/util.ts:32-41` |
| [`PiEvent`](src/base/pi-events.ts.md#interface-PiEvent) | type | ×1 | ×1 | One object of an agent's event stream. | `packages/agent-factory/src/base/pi-events.ts:9` |
| [`TaskRecord`](src/task/tasks.ts.md#interface-TaskRecord) | interface | ×1 | ×2 |  | `packages/agent-factory/src/task/tasks.ts:24-57` |
| [`WaveView`](src/answers.ts.md#interface-WaveView) | interface | ×1 | ×3 | A wave as every client sees it (the contract's shape); the core builds it from the fold and the tasks. | `packages/agent-factory/src/answers.ts:429-484` |
| [`answerSamples`](src/views/view-fixtures.ts.md#interface-answerSamples) | function | ×1 | ×1 | One full answer of each published action, over one fixture brainstorm, plan, waves and workspaces. | `packages/agent-factory/src/views/view-fixtures.ts:608-618` |
| [`feedbackFinding`](src/plan/feedback.ts.md#interface-feedbackFinding) | function | ×1 | ×1 | The finding a piece of feedback is stored as. It has no evidence, so only `importFindings` takes it. | `packages/agent-factory/src/plan/feedback.ts:38-44` |
| [`findBrainstorm`](src/plan/brainstorm.ts.md#interface-findBrainstorm) | function | ×1 | ×1 | The brainstorm of `repo`, or null when it has no brainstorm store. | `packages/agent-factory/src/plan/brainstorm.ts:469-471` |
| [`isBusy`](src/base/util.ts.md#interface-isBusy) | re-export | ×1 | ×1 |  | `packages/agent-factory/src/base/util.ts:14` |
| [`listTasks`](src/task/tasks.ts.md#interface-listTasks) | function | ×1 | ×1 | Every task, oldest first; only those of `repo` when given. Reads every record: with the ids known, use `tasksWithIds`,… | `packages/agent-factory/src/task/tasks.ts:189-192` |
| [`lockTask`](src/task/tasks.ts.md#interface-lockTask) | function | ×1 | ×1 | Takes the task's lock for this process. Throws a `busy` FactoryError of one sentence while a live process holds it. | `packages/agent-factory/src/task/tasks.ts:238-240` |
| [`memoryStoreRoot`](src/base/store.ts.md#interface-memoryStoreRoot) | function | ×1 | ×2 | Where memory-store keeps its stores: `MEMORY_STORE_ROOT`, else `~/.pi/memory_store`. | `packages/agent-factory/src/base/store.ts:19-21` |
| [`nonEmpty`](src/base/util.ts.md#interface-nonEmpty) | function | ×1 | ×1 |  | `packages/agent-factory/src/base/util.ts:179-181` |
| [`planChat`](src/plan/report-finding.ts.md#interface-planChat) | function | ×1 | ×1 | The chat the plan of the store `plan` came from; undefined when the store is no plan or its records name none. | `packages/agent-factory/src/plan/report-finding.ts:149-155` |
| [`regeneratedShapes`](src/views/view-fixtures.ts.md#interface-regeneratedShapes) | function | ×1 | ×1 | The shape file after regenerating it from the samples' shapes (contract `answer-version`): | `packages/agent-factory/src/views/view-fixtures.ts:654-662` |
| [`sampleShapes`](src/views/view-fixtures.ts.md#interface-sampleShapes) | function | ×1 | ×1 | The shape of each published sample, as JSON carries it; a `workspaces.get` view carries no version of its own. | `packages/agent-factory/src/views/view-fixtures.ts:642-646` |
| [`taskLockPath`](src/task/tasks.ts.md#interface-taskLockPath) | function | ×1 | ×1 |  | `packages/agent-factory/src/task/tasks.ts:109-111` |
| [`tasksWithIds`](src/task/tasks.ts.md#interface-tasksWithIds) | function | ×1 | ×1 | The records of the tasks `ids` by id, oldest first, reading no other; a missing or invalid one is left out. | `packages/agent-factory/src/task/tasks.ts:195-197` |
| [`unlockFile`](src/base/lock.ts.md#interface-unlockFile) | re-export | ×1 | ×1 |  | `packages/agent-factory/src/base/lock.ts:20` |
| [`waveFinal`](src/wave/wave-record.ts.md#interface-waveFinal) | constant | ×1 | ×1 |  | `packages/agent-factory/src/wave/wave-record.ts:72` |
| [`writeTask`](src/task/tasks.ts.md#interface-writeTask) | function | ×1 | ×1 |  | `packages/agent-factory/src/task/tasks.ts:135-137` |
| [`writeTaskStart`](src/task/tasks.ts.md#interface-writeTaskStart) | function | ×1 | ×1 | Stores the `/factory start ...` command of a new task; call it before its first `writeTask`: no record exists without… | `packages/agent-factory/src/task/tasks.ts:164-166` |

**`readWave`** · `packages/agent-factory/src/wave/wave-store.ts:316-319` · function · ×2 files · ×2 uses

```ts
export async function readWave(id: string): Promise<WaveFile>
```

The wave's file. A missing wave is a `not_found` `FactoryError`; one whose log cannot be folded an `UnreadableWave`.

**`AgentRole`** · `packages/agent-factory/src/agents/agent-roles.ts:242` · type · ×1 files · ×1 uses

```ts
export type AgentRole
```

**`AgentSession`** · `packages/agent-factory/src/agents/agent-contexts.ts:32` · type · ×1 files · ×1 uses

```ts
export type AgentSession
```

An agent's Pi session: its folder and session id.

**`AnswerShapes`** · `packages/agent-factory/src/views/view-fixtures.ts:623` · type · ×1 files · ×1 uses

```ts
export type AnswerShapes
```

The shape file `answer-shapes.json`: one shape per action.

**`Brainstorm`** · `packages/agent-factory/src/plan/brainstorm.ts:370-385` · type · ×1 files · ×1 uses

```ts
export type Brainstorm
```

**`FactoryError`** · `packages/agent-factory/src/base/util.ts:32-41` · class · ×1 files · ×1 uses

```ts
export class FactoryError extends Error
```

One sentence with a code (`core.ts` names them).

**`PiEvent`** · `packages/agent-factory/src/base/pi-events.ts:9` · type · ×1 files · ×1 uses

```ts
export type PiEvent
```

One object of an agent's event stream.

**`TaskRecord`** · `packages/agent-factory/src/task/tasks.ts:24-57` · interface · ×1 files · ×2 uses

```ts
export interface TaskRecord
```

**`WaveView`** · `packages/agent-factory/src/answers.ts:429-484` · interface · ×1 files · ×3 uses

```ts
export interface WaveView extends Omit<WaveDeclaration, "overrides" | "after" | "isQueued" | "base" | "contracts">
```

A wave as every client sees it (the contract's shape); the core builds it from the fold and the tasks.

**`answerSamples`** · `packages/agent-factory/src/views/view-fixtures.ts:608-618` · function · ×1 files · ×1 uses

```ts
export function answerSamples(): AnswerSamples
```

One full answer of each published action, over one fixture brainstorm, plan, waves and workspaces.

**`feedbackFinding`** · `packages/agent-factory/src/plan/feedback.ts:38-44` · function · ×1 files · ×1 uses

```ts
export function feedbackFinding({ what, cost, suggestion }: Pick<FeedbackParams, "what" | "cost" | "suggestion">): FindingReport
```

The finding a piece of feedback is stored as. It has no evidence, so only `importFindings` takes it.

**`findBrainstorm`** · `packages/agent-factory/src/plan/brainstorm.ts:469-471` · function · ×1 files · ×1 uses

```ts
export function findBrainstorm(repo: string): Brainstorm | null
```

The brainstorm of `repo`, or null when it has no brainstorm store.

**`isBusy`** · `packages/agent-factory/src/base/util.ts:14` · re-export · ×1 files · ×1 uses

**`listTasks`** · `packages/agent-factory/src/task/tasks.ts:189-192` · function · ×1 files · ×1 uses

```ts
export async function listTasks(repo?: string): Promise<TaskRecord[]>
```

Every task, oldest first; only those of `repo` when given. Reads every record: with the ids known, use `tasksWithIds`, to choose them by origin, wave or repo `indexedTasks`.

**`lockTask`** · `packages/agent-factory/src/task/tasks.ts:238-240` · function · ×1 files · ×1 uses

```ts
export async function lockTask(id: string): Promise<void>
```

Takes the task's lock for this process. Throws a `busy` FactoryError of one sentence while a live process holds it.

**`memoryStoreRoot`** · `packages/agent-factory/src/base/store.ts:19-21` · function · ×1 files · ×2 uses

```ts
export function memoryStoreRoot(): string
```

Where memory-store keeps its stores: `MEMORY_STORE_ROOT`, else `~/.pi/memory_store`.

**`nonEmpty`** · `packages/agent-factory/src/base/util.ts:179-181` · function · ×1 files · ×1 uses

```ts
export function nonEmpty(value: unknown): string | undefined
```

**`planChat`** · `packages/agent-factory/src/plan/report-finding.ts:149-155` · function · ×1 files · ×1 uses

```ts
export async function planChat(plan: string): Promise<string | undefined>
```

The chat the plan of the store `plan` came from; undefined when the store is no plan or its records name none.

**`regeneratedShapes`** · `packages/agent-factory/src/views/view-fixtures.ts:654-662` · function · ×1 files · ×1 uses

```ts
export function regeneratedShapes(committed: AnswerShapes, fresh: AnswerShapes): AnswerShapes
```

The shape file after regenerating it from the samples' shapes (contract `answer-version`):
- Same version: the committed paths stay as they are, so a removed or retyped path keeps failing the check; new paths are added
- Raised version, or an action not committed yet: the samples' shape replaces the entry
- Lowered version: refused

**`sampleShapes`** · `packages/agent-factory/src/views/view-fixtures.ts:642-646` · function · ×1 files · ×1 uses

```ts
export function sampleShapes(samples: AnswerSamples): AnswerShapes
```

The shape of each published sample, as JSON carries it; a `workspaces.get` view carries no version of its own.

**`taskLockPath`** · `packages/agent-factory/src/task/tasks.ts:109-111` · function · ×1 files · ×1 uses

```ts
export function taskLockPath(id: string): string
```

**`tasksWithIds`** · `packages/agent-factory/src/task/tasks.ts:195-197` · function · ×1 files · ×1 uses

```ts
export async function tasksWithIds(ids: readonly string[]): Promise<Map<string, TaskRecord>>
```

The records of the tasks `ids` by id, oldest first, reading no other; a missing or invalid one is left out.

**`unlockFile`** · `packages/agent-factory/src/base/lock.ts:20` · re-export · ×1 files · ×1 uses

**`waveFinal`** · `packages/agent-factory/src/wave/wave-record.ts:72` · constant · ×1 files · ×1 uses

```ts
export const waveFinal
```

**`writeTask`** · `packages/agent-factory/src/task/tasks.ts:135-137` · function · ×1 files · ×1 uses

```ts
export async function writeTask(record: TaskRecord): Promise<void>
```

**`writeTaskStart`** · `packages/agent-factory/src/task/tasks.ts:164-166` · function · ×1 files · ×1 uses

```ts
export async function writeTaskStart(id: string, command: string): Promise<void>
```

Stores the `/factory start ...` command of a new task; call it before its first `writeTask`: no record exists without one.
