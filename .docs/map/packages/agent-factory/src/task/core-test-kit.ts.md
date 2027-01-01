# `packages/agent-factory/src/task/core-test-kit.ts`

Shared test kit for the factory's process tests: temporary git repos, factory homes and helpers.

Tests that start real task and wave runners need a factory home, repositories and a clean teardown of their own. This kit gives every test those, can provide a fake Pi engine for agents that have to act, and stops the runners it started afterwards. The wave and scenario test kits build on it.

Consumes:
- The test preload set in bunfig.toml: loading throws when the factory home or memory-store root lies outside the temp dir
- The factory's public actions, called as a client would to start tasks and waves
- The machine file format of machine-settings, written per test to set pi-slots and cores
- harness-bridge's fake native Pi, for tests that run agents as engine threads

Provides:
- A per-file fixture: scratch dir, a fresh case dir and environment per test, runners stopped after each
- A machine file per test with 64 pi-slots unless the test sets others, so a test runs the same on every machine
- A log of what played agents and stand-in runners noted, readable by kind from the test
- Ready-made repositories, tasks, waves, plan stores and session files
- A repository per test copied from one built once per process, for any setup a caller gives
- Ids with a random part per run, so concurrent test runs do not match each other's runners unless they draw the same 16 bits; the wave and task id helpers differ per test only inside a `caseTests` body, the fixed ids are shared by a file's tests
- Releases in the case's own factory home with a copy of the package's code, so a test sees which release a runner started from
- Stopping the tool server of the test's home, also when its lock changes holder during the stop, for tests whose agents run as threads
- The messages a thread coder took (`messagesTaken`) and the state folder of a leased slot
- What a played reviewer says of the earlier findings its prompt lists for settling: all settled, or all still open

Invariants:
- The fixture is set up once at the top of a test file; the helpers are called only inside its tests
- Wave runners are stopped before task runners, else they would start tasks during the teardown
- The setup of a copied repository leaves no linked worktree and no absolute path behind: the copy lies elsewhere
- The key of a copied repository names its whole content: files that run in one process share the originals

State:
- Module variables hold the running file's scratch dir, case dir and PATH, and for the whole process the folders of the repositories it copies
- The log of notes lies in the case dir and is named by `FACTORY_FAKE_PI_LOG`
- The test's machine file is named by `GIGACHAD_MACHINE_FILE` in the process environment

Facts:
- The variables that steer stand-ins start with `FACTORY_`: a runner inherits only allow-listed variables, so one without such a prefix would not reach it
- The played settlements are read from the prompt's section headed `## Earlier findings to settle`, so a changed heading or finding line there makes a played verdict settle nothing
- `stopToolServer` reads the lock's holder at each look and signals it, because a starter hands the lock to its server and a runner still at work starts the next one; while the test's own process holds the lock it waits and signals nothing
- The originals of copied repositories lie in the run's temp folder, not in a file's scratch dir: without `--parallel` or `--isolate` bun keeps this module for all files of a run, and each file removes its scratch dir
- Two repositories a process makes the same way share their first commit's id
- A copied repository's index is refreshed once: it holds the inodes of the original's files, and a git command that trusts it would take every file for changed
- Setting the machine again in the same dir replaces the whole file: earlier settings are not kept
- Reading folders are still set by the environment variable `FACTORY_READING_FOLDERS`, not by the machine file
- PATH drops every directory holding `agent-worktree`, so the real tool is never used
- An engine service or tool server started for a test outlives the starting process: the test must stop it itself
- Removing a home first restores write permission, because dependency checkouts are read-only
- A made release copies only the factory's package; its dependencies are linked to the checkout's node_modules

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
| [`TASK_ENTRY`](#interface-TASK_ENTRY) | constant | ×2 | ×3 |  | `packages/agent-factory/src/task/core-test-kit.ts:246` |
| [`playedSettlements`](#interface-playedSettlements) | function | ×2 | ×2 | What a played reviewer says of the earlier findings its `prompt` lists for settling: each is settled, or none… | `packages/agent-factory/src/task/core-test-kit.ts:194-198` |
| [`stopAllRunners`](#interface-stopAllRunners) | function | ×2 | ×2 | Stops the runners of every wave and task of the factory home, as a case's cleanup does. | `packages/agent-factory/src/task/core-test-kit.ts:59-63` |
| [`stopToolServer`](#interface-stopToolServer) | function | ×2 | ×2 | Stops the tool server of the test's home, which outlives the runners that started it. The lock's holder is read at each… | `packages/agent-factory/src/task/core-test-kit.ts:98-105` |
| [`writeSession`](#interface-writeSession) | function | ×2 | ×2 |  | `packages/agent-factory/src/task/core-test-kit.ts:248-253` |
| [`TAG`](#interface-TAG) | constant | ×1 | ×1 |  | `packages/agent-factory/src/task/core-test-kit.ts:263` |
| [`caseDir`](#interface-caseDir) | constant | ×1 | ×2 |  | `packages/agent-factory/src/task/core-test-kit.ts:46` |
| [`fakeRecord`](#interface-fakeRecord) | function | ×1 | ×1 |  | `packages/agent-factory/src/task/core-test-kit.ts:226-240` |
| [`makeRepo`](#interface-makeRepo) | function | ×1 | ×1 | A repo on `main` with one commit, `factory.yaml` in it unless `withConfig` is false. | `packages/agent-factory/src/task/core-test-kit.ts:130-139` |
| [`recordOf`](#interface-recordOf) | function | ×1 | ×1 | The record of a started task. | `packages/agent-factory/src/task/core-test-kit.ts:176-180` |
| [`runnerHolding`](#interface-runnerHolding) | function | ×1 | ×2 | Starts a runner stand-in with `id` among its arguments and hands it the `lock`, as a poke or `sendCommand` does:… | `packages/agent-factory/src/task/core-test-kit.ts:160-165` |
| [`scratch`](#interface-scratch) | constant | ×1 | ×1 |  | `packages/agent-factory/src/task/core-test-kit.ts:43` |
| [`setMachine`](#interface-setMachine) | function | ×1 | ×1 | Points this process and what it starts to a machine file in `dir` that holds `settings`, with `TEST_FOLDERS` pi-slots… | `packages/agent-factory/src/task/core-test-kit.ts:53-56` |
| [`startPlanStore`](#interface-startPlanStore) | function | ×1 | ×1 | A plan store of `repo` (its own brainstorm) as the approval creates it, without its plan record. | `packages/agent-factory/src/task/core-test-kit.ts:282-284` |
| [`stateEntry`](#interface-stateEntry) | constant | ×1 | ×2 | The state entry of a written session: `gates` is why a started task is left `blocked`. | `packages/agent-factory/src/task/core-test-kit.ts:183` |
| [`ID_1`](#interface-ID_1) | constant | ×0 | ×0 | Fixed task ids of this run. | `packages/agent-factory/src/task/core-test-kit.ts:218` |
| [`ID_2`](#interface-ID_2) | constant | ×0 | ×0 |  | `packages/agent-factory/src/task/core-test-kit.ts:219` |
| [`Listing`](#interface-Listing) | type | ×0 | ×0 |  | `packages/agent-factory/src/task/core-test-kit.ts:279` |
| [`PLAN_COMMIT`](#interface-PLAN_COMMIT) | constant | ×0 | ×0 | The commit message a plan record needs for its plan to land. | `packages/agent-factory/src/task/core-test-kit.ts:290` |
| [`SeededSpecification`](#interface-SeededSpecification) | type | ×0 | ×0 | The fields of a seeded specification record; the record's defaults for the others (`repo` "": the brainstorm's own). | `packages/agent-factory/src/task/core-test-kit.ts:287` |
| [`TASK_AGENTS`](#interface-TASK_AGENTS) | constant | ×0 | ×0 | The launches of a test task's agents. | `packages/agent-factory/src/task/core-test-kit.ts:244` |
| [`approvedPlanStore`](#interface-approvedPlanStore) | function | ×0 | ×0 | A plan store of `repo` with its plan record, which holds `PLAN_COMMIT`, and `specifications` in `repo`'s brainstorm, as… | `packages/agent-factory/src/task/core-test-kit.ts:297-306` |
| [`folderStateDir`](#interface-folderStateDir) | function | ×0 | ×0 | The state folder of the pi-slot or reading folder `slot`, beside its `slot.json`. | `packages/agent-factory/src/task/core-test-kit.ts:108-112` |
| [`handOverEntry`](#interface-handOverEntry) | constant | ×0 | ×0 | The log entry of a hand-over of the coder; `value` over one with nothing done and nothing open. | `packages/agent-factory/src/task/core-test-kit.ts:186-191` |
| [`hangingThread`](#interface-hangingThread) | function | ×0 | ×0 | Gives `session` a thread on the configured engine whose turn ran one tool and then hangs; answers the time of its last… | `packages/agent-factory/src/task/core-test-kit.ts:115-127` |
| [`messagesTaken`](#interface-messagesTaken) | function | ×0 | ×0 | The messages the task's coder took, as its session records them, oldest first. | `packages/agent-factory/src/task/core-test-kit.ts:170-173` |
| [`recordById`](#interface-recordById) | constant | ×0 | ×0 |  | `packages/agent-factory/src/task/core-test-kit.ts:265-269` |
| [`reviewGate`](#interface-reviewGate) | constant | ×0 | ×0 | The fake orchestrator's marker file: each turn holds until it exists (`FACTORY_FAKE_REVIEW_GATE`). | `packages/agent-factory/src/task/core-test-kit.ts:277` |
| [`runnerEnded`](#interface-runnerEnded) | constant | ×0 | ×0 |  | `packages/agent-factory/src/task/core-test-kit.ts:167` |
| [`spec`](#interface-spec) | constant | ×0 | ×0 | A wave task as `waves.start` and `waves.add` take it. | `packages/agent-factory/src/task/core-test-kit.ts:260` |
| [`startCommandOf`](#interface-startCommandOf) | function | ×0 | ×0 | The start command of the fake task `id`, for a case that has it read (`writeTaskStart`). | `packages/agent-factory/src/task/core-test-kit.ts:222-224` |
| [`stateOf`](#interface-stateOf) | constant | ×0 | ×0 |  | `packages/agent-factory/src/task/core-test-kit.ts:141` |
| [`taskEntry`](#interface-taskEntry) | constant | ×0 | ×0 | A wave task as a `tasks` event stores it: `spec` with its task id. | `packages/agent-factory/src/task/core-test-kit.ts:262` |
| [`taskId`](#interface-taskId) | constant | ×0 | ×0 |  | `packages/agent-factory/src/task/core-test-kit.ts:257` |
| [`taskOf`](#interface-taskOf) | constant | ×0 | ×0 |  | `packages/agent-factory/src/task/core-test-kit.ts:270-274` |
| [`testPath`](#interface-testPath) | constant | ×0 | ×0 | A PATH without any directory that holds `agent-worktree`. | `packages/agent-factory/src/task/core-test-kit.ts:45` |
| [`useCoreFixture`](#interface-useCoreFixture) | function | ×0 | ×0 | Sets up the test file's fixture and registers its hooks; call once at the top of the file. | `packages/agent-factory/src/task/core-test-kit.ts:66-90` |
| [`waveId`](#interface-waveId) | constant | ×0 | ×0 | The running test's wave id of series `series` (1-9), number `n`; its task ids `taskId(n)`. | `packages/agent-factory/src/task/core-test-kit.ts:256` |
| [`writeRestingTask`](#interface-writeRestingTask) | function | ×0 | ×0 | Writes a task as an ended runner left it, no process started: its branch at `main`, its session in `state` (`running`:… | `packages/agent-factory/src/task/core-test-kit.ts:204-215` |

<a id="interface-TASK_ENTRY"></a>

**`TASK_ENTRY`** · `packages/agent-factory/src/task/core-test-kit.ts:246` · constant · ×2 files · ×3 uses

```ts
export const TASK_ENTRY
```

<a id="interface-playedSettlements"></a>

**`playedSettlements`** · `packages/agent-factory/src/task/core-test-kit.ts:194-198` · function · ×2 files · ×2 uses

```ts
export function playedSettlements(prompt: string, isSettled = true): EarlierFinding[]
```

What a played reviewer says of the earlier findings its `prompt` lists for settling: each is settled, or none (`isSettled` false).

<a id="interface-stopAllRunners"></a>

**`stopAllRunners`** · `packages/agent-factory/src/task/core-test-kit.ts:59-63` · function · ×2 files · ×2 uses

```ts
export async function stopAllRunners(): Promise<void>
```

Stops the runners of every wave and task of the factory home, as a case's cleanup does.

<a id="interface-stopToolServer"></a>

**`stopToolServer`** · `packages/agent-factory/src/task/core-test-kit.ts:98-105` · function · ×2 files · ×2 uses

```ts
export async function stopToolServer(): Promise<void>
```

Stops the tool server of the test's home, which outlives the runners that started it. The lock's holder is read at
each look: a starter hands the lock to its server, and a runner still at work starts the next one. While this process
holds it, the look waits: it must not signal itself. A server killed, or ended while it still starts, leaves its lock
behind: a holder that no longer runs counts as stopped.

<a id="interface-writeSession"></a>

**`writeSession`** · `packages/agent-factory/src/task/core-test-kit.ts:248-253` · function · ×2 files · ×2 uses

```ts
export function writeSession(record: TaskRecord, entries: object[]): string
```

<a id="interface-TAG"></a>

**`TAG`** · `packages/agent-factory/src/task/core-test-kit.ts:263` · constant · ×1 files · ×1 uses

```ts
export const TAG
```

<a id="interface-caseDir"></a>

**`caseDir`** · `packages/agent-factory/src/task/core-test-kit.ts:46` · constant · ×1 files · ×2 uses

```ts
export let caseDir: string
```

<a id="interface-fakeRecord"></a>

**`fakeRecord`** · `packages/agent-factory/src/task/core-test-kit.ts:226-240` · function · ×1 files · ×1 uses

```ts
export function fakeRecord(id: string, repo: string): TaskRecord
```

<a id="interface-makeRepo"></a>

**`makeRepo`** · `packages/agent-factory/src/task/core-test-kit.ts:130-139` · function · ×1 files · ×1 uses

```ts
export function makeRepo(withConfig = true, name = "repo"): string
```

A repo on `main` with one commit, `factory.yaml` in it unless `withConfig` is false.

<a id="interface-recordOf"></a>

**`recordOf`** · `packages/agent-factory/src/task/core-test-kit.ts:176-180` · function · ×1 files · ×1 uses

```ts
export async function recordOf(view: TaskView): Promise<TaskRecord>
```

The record of a started task.

<a id="interface-runnerHolding"></a>

**`runnerHolding`** · `packages/agent-factory/src/task/core-test-kit.ts:160-165` · function · ×1 files · ×2 uses

```ts
export async function runnerHolding(lock: string, id: string, env: Record<string, string | undefined>, script = RUNNER_STAND_IN): Promise<Bun.Subprocess>
```

Starts a runner stand-in with `id` among its arguments and hands it the `lock`, as a poke or `sendCommand` does:
`liveWaveRunners` or `liveRunners` finds it. It ends once `$FACTORY_FAKE_RUNNER_END` exists, sending nothing but giving the lock
up (a killed one leaves it behind), or runs the given `script` (`bun -e`) instead.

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

**`startPlanStore`** · `packages/agent-factory/src/task/core-test-kit.ts:282-284` · function · ×1 files · ×1 uses

```ts
export async function startPlanStore(repo: string): Promise<PlanState>
```

A plan store of `repo` (its own brainstorm) as the approval creates it, without its plan record.

<a id="interface-stateEntry"></a>

**`stateEntry`** · `packages/agent-factory/src/task/core-test-kit.ts:183` · constant · ×1 files · ×2 uses

```ts
export const stateEntry
```

The state entry of a written session: `gates` is why a started task is left `blocked`.

<a id="interface-ID_1"></a>

**`ID_1`** · `packages/agent-factory/src/task/core-test-kit.ts:218` · constant · ×0 files · ×0 uses

```ts
export const ID_1
```

Fixed task ids of this run.

<a id="interface-ID_2"></a>

**`ID_2`** · `packages/agent-factory/src/task/core-test-kit.ts:219` · constant · ×0 files · ×0 uses

```ts
export const ID_2
```

<a id="interface-Listing"></a>

**`Listing`** · `packages/agent-factory/src/task/core-test-kit.ts:279` · type · ×0 files · ×0 uses

```ts
export type Listing
```

<a id="interface-PLAN_COMMIT"></a>

**`PLAN_COMMIT`** · `packages/agent-factory/src/task/core-test-kit.ts:290` · constant · ×0 files · ×0 uses

```ts
export const PLAN_COMMIT
```

The commit message a plan record needs for its plan to land.

<a id="interface-SeededSpecification"></a>

**`SeededSpecification`** · `packages/agent-factory/src/task/core-test-kit.ts:287` · type · ×0 files · ×0 uses

```ts
export type SeededSpecification
```

The fields of a seeded specification record; the record's defaults for the others (`repo` "": the brainstorm's own).

<a id="interface-TASK_AGENTS"></a>

**`TASK_AGENTS`** · `packages/agent-factory/src/task/core-test-kit.ts:244` · constant · ×0 files · ×0 uses

```ts
export const TASK_AGENTS: TaskAgents
```

The launches of a test task's agents.

<a id="interface-approvedPlanStore"></a>

**`approvedPlanStore`** · `packages/agent-factory/src/task/core-test-kit.ts:297-306` · function · ×0 files · ×0 uses

```ts
export async function approvedPlanStore(repo: string, specifications: SeededSpecification[] = []): Promise<{ plan: PlanState; planId: string; specificationIds: string[] }>
```

A plan store of `repo` with its plan record, which holds `PLAN_COMMIT`, and `specifications` in `repo`'s brainstorm, as the approval leaves them;
`specificationIds` in the order given. Without specifications the record is unapproved: the approval refuses an
approved plan without any, and a final wave runs the approval (`landFinishedPlan`), which would note that refusal.

<a id="interface-folderStateDir"></a>

**`folderStateDir`** · `packages/agent-factory/src/task/core-test-kit.ts:108-112` · function · ×0 files · ×0 uses

```ts
export function folderStateDir(slot: PiSlot): string
```

The state folder of the pi-slot or reading folder `slot`, beside its `slot.json`.

<a id="interface-handOverEntry"></a>

**`handOverEntry`** · `packages/agent-factory/src/task/core-test-kit.ts:186-191` · constant · ×0 files · ×0 uses

```ts
export const handOverEntry
```

The log entry of a hand-over of the coder; `value` over one with nothing done and nothing open.

<a id="interface-hangingThread"></a>

**`hangingThread`** · `packages/agent-factory/src/task/core-test-kit.ts:115-127` · function · ×0 files · ×0 uses

```ts
export async function hangingThread(session: AgentSession): Promise<string>
```

Gives `session` a thread on the configured engine whose turn ran one tool and then hangs; answers the time of its last item.

<a id="interface-messagesTaken"></a>

**`messagesTaken`** · `packages/agent-factory/src/task/core-test-kit.ts:170-173` · function · ×0 files · ×0 uses

```ts
export async function messagesTaken({ sessionDir, sessionId }: TaskRecord): Promise<string[]>
```

The messages the task's coder took, as its session records them, oldest first.

<a id="interface-recordById"></a>

**`recordById`** · `packages/agent-factory/src/task/core-test-kit.ts:265-269` · constant · ×0 files · ×0 uses

```ts
export const recordById
```

<a id="interface-reviewGate"></a>

**`reviewGate`** · `packages/agent-factory/src/task/core-test-kit.ts:277` · constant · ×0 files · ×0 uses

```ts
export const reviewGate
```

The fake orchestrator's marker file: each turn holds until it exists (`FACTORY_FAKE_REVIEW_GATE`).

<a id="interface-runnerEnded"></a>

**`runnerEnded`** · `packages/agent-factory/src/task/core-test-kit.ts:167` · constant · ×0 files · ×0 uses

```ts
export const runnerEnded
```

<a id="interface-spec"></a>

**`spec`** · `packages/agent-factory/src/task/core-test-kit.ts:260` · constant · ×0 files · ×0 uses

```ts
export const spec
```

A wave task as `waves.start` and `waves.add` take it.

<a id="interface-startCommandOf"></a>

**`startCommandOf`** · `packages/agent-factory/src/task/core-test-kit.ts:222-224` · function · ×0 files · ×0 uses

```ts
export function startCommandOf(id: string): string
```

The start command of the fake task `id`, for a case that has it read (`writeTaskStart`).

<a id="interface-stateOf"></a>

**`stateOf`** · `packages/agent-factory/src/task/core-test-kit.ts:141` · constant · ×0 files · ×0 uses

```ts
export const stateOf
```

<a id="interface-taskEntry"></a>

**`taskEntry`** · `packages/agent-factory/src/task/core-test-kit.ts:262` · constant · ×0 files · ×0 uses

```ts
export const taskEntry
```

A wave task as a `tasks` event stores it: `spec` with its task id.

<a id="interface-taskId"></a>

**`taskId`** · `packages/agent-factory/src/task/core-test-kit.ts:257` · constant · ×0 files · ×0 uses

```ts
export const taskId
```

<a id="interface-taskOf"></a>

**`taskOf`** · `packages/agent-factory/src/task/core-test-kit.ts:270-274` · constant · ×0 files · ×0 uses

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

**`waveId`** · `packages/agent-factory/src/task/core-test-kit.ts:256` · constant · ×0 files · ×0 uses

```ts
export const waveId
```

The running test's wave id of series `series` (1-9), number `n`; its task ids `taskId(n)`.

<a id="interface-writeRestingTask"></a>

**`writeRestingTask`** · `packages/agent-factory/src/task/core-test-kit.ts:204-215` · function · ×0 files · ×0 uses

```ts
export async function writeRestingTask(repo: string, state: State = "blocked", fields: Partial<TaskRecord> = {}): Promise<TaskRecord>
```

Writes a task as an ended runner left it, no process started: its branch at `main`, its session in `state`
(`running`: its runner died). `fields` override `fakeRecord`'s. A real runner can take it up.
