# `packages/agent-factory/src/task/core-test-kit.ts`

Shared fixture of the factory's task and wave tests: a factory home per test, ready-made tasks and plan stores

Tests that start real task and wave runners need a factory home, repositories and a clean teardown of their own. Helpers that need only base/ are in base/base-test-kit.ts, those that run an action in actions/actions-test-kit.ts.

Consumes:
- The helpers of base/base-test-kit.ts, whose loading checks that the factory home and memory-store root lie in the temp dir
- The machine file format of machine-settings, written per test to set pi-slots and cores
- harness-bridge's fake native Pi, for the thread of an agent that hangs

Provides:
- A per-file fixture: scratch dir, a fresh case dir and environment per test, runners stopped after each
- A machine file per test with 64 pi-slots unless the test sets others, so a test runs the same on every machine
- Ready-made repositories, tasks, plan stores and session files
- Stopping every wave and task runner, and the tool server of the test's home
- The messages a thread coder took and the state folder of a leased slot

Invariants:
- Imports neither `core.ts` nor an action, so a change of a card or an action selects no test through this kit
- The fixture is set up once at the top of a test file; its helpers are called only inside that file's tests
- Wave runners are stopped before task runners, else they would start tasks during the teardown

State:
- Module variables hold the running file's scratch dir, case dir and PATH
- The test's machine file is named by `GIGACHAD_MACHINE_FILE` in the process environment

Facts:
- Setting the machine again in the same dir replaces the whole file: earlier settings are not kept
- Reading folders are set by the environment variable `FACTORY_READING_FOLDERS`, not by the machine file
- PATH drops every directory holding `agent-worktree`, so the real tool is not used
- A tool server started for a test outlives the starting process: the test must stop it itself
- The fixed ids are shared by a file's tests; the wave and task id helpers differ per test only inside a `caseTests` body

## Directory

- [`packages/agent-factory/src/task/`](../task.md)

## Imports

- [`packages/agent-factory/src/agents/agent-contexts.ts`](../agents/agent-contexts.ts.md)
- [`packages/agent-factory/src/agents/agent-runs.ts`](../agents/agent-runs.ts.md)
- [`packages/agent-factory/src/agents/thread-transcript.ts`](../agents/thread-transcript.ts.md)
- [`packages/agent-factory/src/agents/tool-server.ts`](../agents/tool-server.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/base-test-kit.ts`](../base/base-test-kit.ts.md)
- [`packages/agent-factory/src/base/engine.ts`](../base/engine.ts.md)
- [`packages/agent-factory/src/base/home.ts`](../base/home.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](../base/lock.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](../base/settings.ts.md)
- [`packages/agent-factory/src/base/spawn.ts`](../base/spawn.ts.md)
- [`packages/agent-factory/src/plan/brainstorm.ts`](../plan/brainstorm.ts.md)
- [`packages/agent-factory/src/plan/plan-store.ts`](../plan/plan-store.ts.md)
- [`packages/agent-factory/src/pool/pi-slots.ts`](../pool/pi-slots.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](launch.ts.md)
- [`packages/agent-factory/src/task/session-inbox.ts`](session-inbox.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](tasks.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-test-kit.ts`](../actions/actions-test-kit.ts.md)
- [`packages/agent-factory/src/agents/scout-test-kit.ts`](../agents/scout-test-kit.ts.md)
- [`packages/agent-factory/src/central-worktree/central-test-kit.ts`](../central-worktree/central-test-kit.ts.md)
- [`packages/agent-factory/src/scenarios/scenario-kit.ts`](../scenarios/scenario-kit.ts.md)
- [`packages/agent-factory/src/wave/in-process-agents-test-kit.ts`](../wave/in-process-agents-test-kit.ts.md)
- [`packages/agent-factory/src/wave/wave-test-kit.ts`](../wave/wave-test-kit.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TASK_ENTRY`](#interface-TASK_ENTRY) | constant | ×2 | ×3 |  | `packages/agent-factory/src/task/core-test-kit.ts:213` |
| [`stopAllRunners`](#interface-stopAllRunners) | function | ×2 | ×2 | Stops the runners of every wave and task of the factory home, as a case's cleanup does. | `packages/agent-factory/src/task/core-test-kit.ts:59-63` |
| [`stopToolServer`](#interface-stopToolServer) | function | ×2 | ×2 | Stops the tool server of the test's home, which outlives the runners that started it. | `packages/agent-factory/src/task/core-test-kit.ts:93-98` |
| [`TAG`](#interface-TAG) | constant | ×1 | ×1 |  | `packages/agent-factory/src/task/core-test-kit.ts:230` |
| [`fakeRecord`](#interface-fakeRecord) | function | ×1 | ×1 |  | `packages/agent-factory/src/task/core-test-kit.ts:192-207` |
| [`makeRepo`](#interface-makeRepo) | function | ×1 | ×1 | A repo on `main` with one commit, `factory.yaml` in it unless `withConfig` is false. | `packages/agent-factory/src/task/core-test-kit.ts:123-132` |
| [`recordOf`](#interface-recordOf) | function | ×1 | ×1 | The record of a started task. | `packages/agent-factory/src/task/core-test-kit.ts:163-167` |
| [`scratch`](#interface-scratch) | constant | ×1 | ×1 |  | `packages/agent-factory/src/task/core-test-kit.ts:43` |
| [`setMachine`](#interface-setMachine) | function | ×1 | ×1 | Points this process and what it starts to a machine file in `dir` that holds `settings`, with `TEST_FOLDERS` pi-slots… | `packages/agent-factory/src/task/core-test-kit.ts:53-56` |
| [`startPlanStore`](#interface-startPlanStore) | function | ×1 | ×1 | A plan store of `repo` (its own brainstorm) as the approval creates it, without its plan record. | `packages/agent-factory/src/task/core-test-kit.ts:249-251` |
| [`stateEntry`](#interface-stateEntry) | constant | ×1 | ×2 | The state entry of a written session: `gates` is why a started task is left `blocked`. | `packages/agent-factory/src/task/core-test-kit.ts:170` |
| [`writeSession`](#interface-writeSession) | function | ×1 | ×1 |  | `packages/agent-factory/src/task/core-test-kit.ts:215-220` |
| [`ID_1`](#interface-ID_1) | constant | ×0 | ×0 | Fixed task ids of this run. | `packages/agent-factory/src/task/core-test-kit.ts:189` |
| [`ID_2`](#interface-ID_2) | constant | ×0 | ×0 |  | `packages/agent-factory/src/task/core-test-kit.ts:190` |
| [`Listing`](#interface-Listing) | type | ×0 | ×0 |  | `packages/agent-factory/src/task/core-test-kit.ts:246` |
| [`SeededSpecification`](#interface-SeededSpecification) | type | ×0 | ×0 | The fields of a seeded specification record; the record's defaults for the others (`repo` "": the brainstorm's own). | `packages/agent-factory/src/task/core-test-kit.ts:254` |
| [`TASK_AGENTS`](#interface-TASK_AGENTS) | constant | ×0 | ×0 | The launches of a test task's agents. | `packages/agent-factory/src/task/core-test-kit.ts:211` |
| [`approvedPlanStore`](#interface-approvedPlanStore) | function | ×0 | ×0 | A plan store of `repo` with its plan record and `specifications` in `repo`'s brainstorm, as the approval leaves them;… | `packages/agent-factory/src/task/core-test-kit.ts:261-270` |
| [`caseDir`](#interface-caseDir) | constant | ×0 | ×0 |  | `packages/agent-factory/src/task/core-test-kit.ts:46` |
| [`folderStateDir`](#interface-folderStateDir) | function | ×0 | ×0 | The state folder of the pi-slot or reading folder `slot`, beside its `slot.json`. | `packages/agent-factory/src/task/core-test-kit.ts:101-105` |
| [`hangingThread`](#interface-hangingThread) | function | ×0 | ×0 | Gives `session` a thread on the configured engine whose turn ran one tool and then hangs; answers the time of its last… | `packages/agent-factory/src/task/core-test-kit.ts:108-120` |
| [`messagesTaken`](#interface-messagesTaken) | function | ×0 | ×0 | The messages the task's coder took, as its session records them, oldest first. | `packages/agent-factory/src/task/core-test-kit.ts:157-160` |
| [`recordById`](#interface-recordById) | constant | ×0 | ×0 |  | `packages/agent-factory/src/task/core-test-kit.ts:232-236` |
| [`reviewGate`](#interface-reviewGate) | constant | ×0 | ×0 | The fake orchestrator's marker file: each turn holds until it exists (`FAKE_REVIEW_GATE`). | `packages/agent-factory/src/task/core-test-kit.ts:244` |
| [`runnerEnded`](#interface-runnerEnded) | constant | ×0 | ×0 |  | `packages/agent-factory/src/task/core-test-kit.ts:154` |
| [`runnerHolding`](#interface-runnerHolding) | function | ×0 | ×0 | Starts a runner stand-in with `id` among its arguments and hands it the `lock`, as a poke or `sendCommand` does:… | `packages/agent-factory/src/task/core-test-kit.ts:147-152` |
| [`spec`](#interface-spec) | constant | ×0 | ×0 | A wave task as `waves.start` and `waves.add` take it. | `packages/agent-factory/src/task/core-test-kit.ts:227` |
| [`stateOf`](#interface-stateOf) | constant | ×0 | ×0 |  | `packages/agent-factory/src/task/core-test-kit.ts:134` |
| [`taskEntry`](#interface-taskEntry) | constant | ×0 | ×0 | A wave task as a `tasks` event stores it: `spec` with its task id. | `packages/agent-factory/src/task/core-test-kit.ts:229` |
| [`taskId`](#interface-taskId) | constant | ×0 | ×0 |  | `packages/agent-factory/src/task/core-test-kit.ts:224` |
| [`taskOf`](#interface-taskOf) | constant | ×0 | ×0 |  | `packages/agent-factory/src/task/core-test-kit.ts:237-241` |
| [`testPath`](#interface-testPath) | constant | ×0 | ×0 | A PATH without any directory that holds `agent-worktree`. | `packages/agent-factory/src/task/core-test-kit.ts:45` |
| [`useCoreFixture`](#interface-useCoreFixture) | function | ×0 | ×0 | Sets up the test file's fixture and registers its hooks; call once at the top of the file. | `packages/agent-factory/src/task/core-test-kit.ts:66-90` |
| [`waveId`](#interface-waveId) | constant | ×0 | ×0 | The running test's wave id of series `series` (1-9), number `n`; its task ids `taskId(n)`. | `packages/agent-factory/src/task/core-test-kit.ts:223` |
| [`writeRestingTask`](#interface-writeRestingTask) | function | ×0 | ×0 | Writes a task as an ended runner left it, no process started: its branch at `main`, its session in `state` (`running`:… | `packages/agent-factory/src/task/core-test-kit.ts:176-186` |

<a id="interface-TASK_ENTRY"></a>

**`TASK_ENTRY`** · `packages/agent-factory/src/task/core-test-kit.ts:213` · constant · ×2 files · ×3 uses

```ts
export const TASK_ENTRY
```

<a id="interface-stopAllRunners"></a>

**`stopAllRunners`** · `packages/agent-factory/src/task/core-test-kit.ts:59-63` · function · ×2 files · ×2 uses

```ts
export async function stopAllRunners(): Promise<void>
```

Stops the runners of every wave and task of the factory home, as a case's cleanup does.

<a id="interface-stopToolServer"></a>

**`stopToolServer`** · `packages/agent-factory/src/task/core-test-kit.ts:93-98` · function · ×2 files · ×2 uses

```ts
export async function stopToolServer(): Promise<void>
```

Stops the tool server of the test's home, which outlives the runners that started it.

<a id="interface-TAG"></a>

**`TAG`** · `packages/agent-factory/src/task/core-test-kit.ts:230` · constant · ×1 files · ×1 uses

```ts
export const TAG
```

<a id="interface-fakeRecord"></a>

**`fakeRecord`** · `packages/agent-factory/src/task/core-test-kit.ts:192-207` · function · ×1 files · ×1 uses

```ts
export function fakeRecord(id: string, repo: string): TaskRecord
```

<a id="interface-makeRepo"></a>

**`makeRepo`** · `packages/agent-factory/src/task/core-test-kit.ts:123-132` · function · ×1 files · ×1 uses

```ts
export function makeRepo(withConfig = true, name = "repo"): string
```

A repo on `main` with one commit, `factory.yaml` in it unless `withConfig` is false.

<a id="interface-recordOf"></a>

**`recordOf`** · `packages/agent-factory/src/task/core-test-kit.ts:163-167` · function · ×1 files · ×1 uses

```ts
export async function recordOf(view: TaskView): Promise<TaskRecord>
```

The record of a started task.

<a id="interface-scratch"></a>

**`scratch`** · `packages/agent-factory/src/task/core-test-kit.ts:43` · constant · ×1 files · ×1 uses

```ts
export let scratch: string
```

<a id="interface-setMachine"></a>

**`setMachine`** · `packages/agent-factory/src/task/core-test-kit.ts:53-56` · function · ×1 files · ×1 uses

```ts
export function setMachine(settings: Partial<MachineSettings>, dir = caseDir): void
```

Points this process and what it starts to a machine file in `dir` that holds `settings`, with `TEST_FOLDERS` pi-slots unless they say otherwise.

<a id="interface-startPlanStore"></a>

**`startPlanStore`** · `packages/agent-factory/src/task/core-test-kit.ts:249-251` · function · ×1 files · ×1 uses

```ts
export async function startPlanStore(repo: string): Promise<PlanState>
```

A plan store of `repo` (its own brainstorm) as the approval creates it, without its plan record.

<a id="interface-stateEntry"></a>

**`stateEntry`** · `packages/agent-factory/src/task/core-test-kit.ts:170` · constant · ×1 files · ×2 uses

```ts
export const stateEntry
```

The state entry of a written session: `gates` is why a started task is left `blocked`.

<a id="interface-writeSession"></a>

**`writeSession`** · `packages/agent-factory/src/task/core-test-kit.ts:215-220` · function · ×1 files · ×1 uses

```ts
export function writeSession(record: TaskRecord, entries: object[]): string
```

<a id="interface-ID_1"></a>

**`ID_1`** · `packages/agent-factory/src/task/core-test-kit.ts:189` · constant · ×0 files · ×0 uses

```ts
export const ID_1
```

Fixed task ids of this run.

<a id="interface-ID_2"></a>

**`ID_2`** · `packages/agent-factory/src/task/core-test-kit.ts:190` · constant · ×0 files · ×0 uses

```ts
export const ID_2
```

<a id="interface-Listing"></a>

**`Listing`** · `packages/agent-factory/src/task/core-test-kit.ts:246` · type · ×0 files · ×0 uses

```ts
export type Listing
```

<a id="interface-SeededSpecification"></a>

**`SeededSpecification`** · `packages/agent-factory/src/task/core-test-kit.ts:254` · type · ×0 files · ×0 uses

```ts
export type SeededSpecification
```

The fields of a seeded specification record; the record's defaults for the others (`repo` "": the brainstorm's own).

<a id="interface-TASK_AGENTS"></a>

**`TASK_AGENTS`** · `packages/agent-factory/src/task/core-test-kit.ts:211` · constant · ×0 files · ×0 uses

```ts
export const TASK_AGENTS: TaskAgents
```

The launches of a test task's agents.

<a id="interface-approvedPlanStore"></a>

**`approvedPlanStore`** · `packages/agent-factory/src/task/core-test-kit.ts:261-270` · function · ×0 files · ×0 uses

```ts
export async function approvedPlanStore(repo: string, specifications: SeededSpecification[] = []): Promise<{ plan: PlanState; planId: string; specificationIds: string[] }>
```

A plan store of `repo` with its plan record and `specifications` in `repo`'s brainstorm, as the approval leaves them;
`specificationIds` in the order given. Without specifications the record is unapproved: the approval refuses an
approved plan without any, and a final wave runs the approval (`landFinishedPlan`), which would note that refusal.

<a id="interface-caseDir"></a>

**`caseDir`** · `packages/agent-factory/src/task/core-test-kit.ts:46` · constant · ×0 files · ×0 uses

```ts
export let caseDir: string
```

<a id="interface-folderStateDir"></a>

**`folderStateDir`** · `packages/agent-factory/src/task/core-test-kit.ts:101-105` · function · ×0 files · ×0 uses

```ts
export function folderStateDir(slot: PiSlot): string
```

The state folder of the pi-slot or reading folder `slot`, beside its `slot.json`.

<a id="interface-hangingThread"></a>

**`hangingThread`** · `packages/agent-factory/src/task/core-test-kit.ts:108-120` · function · ×0 files · ×0 uses

```ts
export async function hangingThread(session: AgentSession): Promise<string>
```

Gives `session` a thread on the configured engine whose turn ran one tool and then hangs; answers the time of its last item.

<a id="interface-messagesTaken"></a>

**`messagesTaken`** · `packages/agent-factory/src/task/core-test-kit.ts:157-160` · function · ×0 files · ×0 uses

```ts
export async function messagesTaken({ sessionDir, sessionId }: TaskRecord): Promise<string[]>
```

The messages the task's coder took, as its session records them, oldest first.

<a id="interface-recordById"></a>

**`recordById`** · `packages/agent-factory/src/task/core-test-kit.ts:232-236` · constant · ×0 files · ×0 uses

```ts
export const recordById
```

<a id="interface-reviewGate"></a>

**`reviewGate`** · `packages/agent-factory/src/task/core-test-kit.ts:244` · constant · ×0 files · ×0 uses

```ts
export const reviewGate
```

The fake orchestrator's marker file: each turn holds until it exists (`FAKE_REVIEW_GATE`).

<a id="interface-runnerEnded"></a>

**`runnerEnded`** · `packages/agent-factory/src/task/core-test-kit.ts:154` · constant · ×0 files · ×0 uses

```ts
export const runnerEnded
```

<a id="interface-runnerHolding"></a>

**`runnerHolding`** · `packages/agent-factory/src/task/core-test-kit.ts:147-152` · function · ×0 files · ×0 uses

```ts
export async function runnerHolding(lock: string, id: string, env: Record<string, string | undefined>, script = RUNNER_STAND_IN): Promise<Bun.Subprocess>
```

Starts a runner stand-in with `id` among its arguments and hands it the `lock`, as a poke or `sendCommand` does:
`liveWaveRunners` or `liveRunners` finds it. It ends once `$FAKE_RUNNER_END` exists, sending nothing, or runs the
given `script` (`bun -e`) instead.

<a id="interface-spec"></a>

**`spec`** · `packages/agent-factory/src/task/core-test-kit.ts:227` · constant · ×0 files · ×0 uses

```ts
export const spec
```

A wave task as `waves.start` and `waves.add` take it.

<a id="interface-stateOf"></a>

**`stateOf`** · `packages/agent-factory/src/task/core-test-kit.ts:134` · constant · ×0 files · ×0 uses

```ts
export const stateOf
```

<a id="interface-taskEntry"></a>

**`taskEntry`** · `packages/agent-factory/src/task/core-test-kit.ts:229` · constant · ×0 files · ×0 uses

```ts
export const taskEntry
```

A wave task as a `tasks` event stores it: `spec` with its task id.

<a id="interface-taskId"></a>

**`taskId`** · `packages/agent-factory/src/task/core-test-kit.ts:224` · constant · ×0 files · ×0 uses

```ts
export const taskId
```

<a id="interface-taskOf"></a>

**`taskOf`** · `packages/agent-factory/src/task/core-test-kit.ts:237-241` · constant · ×0 files · ×0 uses

```ts
export const taskOf
```

<a id="interface-testPath"></a>

**`testPath`** · `packages/agent-factory/src/task/core-test-kit.ts:45` · constant · ×0 files · ×0 uses

```ts
export let testPath: string
```

A PATH without any directory that holds `agent-worktree`.

<a id="interface-useCoreFixture"></a>

**`useCoreFixture`** · `packages/agent-factory/src/task/core-test-kit.ts:66-90` · function · ×0 files · ×0 uses

```ts
export function useCoreFixture(): void
```

Sets up the test file's fixture and registers its hooks; call once at the top of the file.

<a id="interface-waveId"></a>

**`waveId`** · `packages/agent-factory/src/task/core-test-kit.ts:223` · constant · ×0 files · ×0 uses

```ts
export const waveId
```

The running test's wave id of series `series` (1-9), number `n`; its task ids `taskId(n)`.

<a id="interface-writeRestingTask"></a>

**`writeRestingTask`** · `packages/agent-factory/src/task/core-test-kit.ts:176-186` · function · ×0 files · ×0 uses

```ts
export async function writeRestingTask(repo: string, state: State = "blocked", fields: Partial<TaskRecord> = {}): Promise<TaskRecord>
```

Writes a task as an ended runner left it, no process started: its branch at `main`, its session in `state`
(`running`: its runner died). `fields` override `fakeRecord`'s. A real runner can take it up.
