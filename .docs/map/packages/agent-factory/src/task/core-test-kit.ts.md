# `packages/agent-factory/src/task/core-test-kit.ts`

What the tests that run the factory's processes share: real git repos in a temp dir and one fake `pi` (never a model,…

## Directory

- [`packages/agent-factory/src/task/`](../task.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](../base/lock.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](../base/settings.ts.md)
- [`packages/agent-factory/src/base/spawn.ts`](../base/spawn.ts.md)
- [`packages/agent-factory/src/core.ts`](../core.ts.md)
- [`packages/agent-factory/src/plan/brainstorm.ts`](../plan/brainstorm.ts.md)
- [`packages/agent-factory/src/plan/plan-store.ts`](../plan/plan-store.ts.md)
- [`packages/agent-factory/src/pool/pi-slots.ts`](../pool/pi-slots.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](launch.ts.md)
- [`packages/agent-factory/src/task/session-inbox.ts`](session-inbox.ts.md)
- [`packages/agent-factory/src/task/state.ts`](state.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](tasks.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)
- [`packages/harness-bridge/src/pi/client.ts`](../../../harness-bridge/src/pi/client.ts.md)

## Imported by

- [`packages/agent-factory/src/scenarios/scenario-kit.ts`](../scenarios/scenario-kit.ts.md)
- [`packages/agent-factory/src/wave/wave-test-kit.ts`](../wave/wave-test-kit.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`git`](#interface-git) | function | ×2 | ×19 |  | `packages/agent-factory/src/task/core-test-kit.ts:516-518` |
| [`removeHome`](#interface-removeHome) | function | ×2 | ×2 | Stops every process whose command line holds `home` (a unique temporary directory), then removes it. | `packages/agent-factory/src/task/core-test-kit.ts:483-508` |
| [`stopPiSlotHosts`](#interface-stopPiSlotHosts) | function | ×2 | ×2 | Stops the host of every pi-slot of the test's home: a host keeps the environment of the case that started it. | `packages/agent-factory/src/task/core-test-kit.ts:450-458` |
| [`GIT_ENV`](#interface-GIT_ENV) | constant | ×1 | ×1 | The git identity and config every fixture runs git with. | `packages/agent-factory/src/task/core-test-kit.ts:388-395` |
| [`TASK_ENTRY`](#interface-TASK_ENTRY) | constant | ×1 | ×2 |  | `packages/agent-factory/src/task/core-test-kit.ts:632` |
| [`caseDigits`](#interface-caseDigits) | constant | ×1 | ×2 | `n` as the last group of an id: 12 digits. | `packages/agent-factory/src/task/core-test-kit.ts:371` |
| [`caseSerial`](#interface-caseSerial) | constant | ×1 | ×5 | The running test's serial, 1 and up; 0 outside a `caseTests` body. | `packages/agent-factory/src/task/core-test-kit.ts:368` |
| [`caseTests`](#interface-caseTests) | function | ×1 | ×2 | A `test` whose body (after `setup`, when given) runs in a scope of its own. | `packages/agent-factory/src/task/core-test-kit.ts:374-385` |
| [`restoreEnv`](#interface-restoreEnv) | function | ×1 | ×1 | Sets the environment back to `saved`: a variable set since is removed. | `packages/agent-factory/src/task/core-test-kit.ts:511-514` |
| [`until`](#interface-until) | function | ×1 | ×1 |  | `packages/agent-factory/src/task/core-test-kit.ts:543-549` |
| [`writeFakePi`](#interface-writeFakePi) | function | ×1 | ×1 | Writes the fake `pi` into `bin` (put it first on PATH). | `packages/agent-factory/src/task/core-test-kit.ts:345-349` |
| [`FakePiEngine`](#interface-FakePiEngine) | type | ×0 | ×0 | A Pi engine on harness-bridge's fake native Pi, its agent and state dirs under a test's own dir. | `packages/agent-factory/src/task/core-test-kit.ts:461-468` |
| [`ID_1`](#interface-ID_1) | constant | ×0 | ×0 |  | `packages/agent-factory/src/task/core-test-kit.ts:607` |
| [`ID_2`](#interface-ID_2) | constant | ×0 | ×0 |  | `packages/agent-factory/src/task/core-test-kit.ts:608` |
| [`ID_3`](#interface-ID_3) | constant | ×0 | ×0 |  | `packages/agent-factory/src/task/core-test-kit.ts:609` |
| [`Listing`](#interface-Listing) | type | ×0 | ×0 |  | `packages/agent-factory/src/task/core-test-kit.ts:677` |
| [`RUN`](#interface-RUN) | constant | ×0 | ×0 | Part of every fixed id and session id here: a concurrent test run (another worktree) never matches these runners. | `packages/agent-factory/src/task/core-test-kit.ts:606` |
| [`SeededSpecification`](#interface-SeededSpecification) | type | ×0 | ×0 | The fields of a seeded specification record; the record's defaults for the others (`repo` "": the brainstorm's own). | `packages/agent-factory/src/task/core-test-kit.ts:685` |
| [`TAG`](#interface-TAG) | constant | ×0 | ×0 |  | `packages/agent-factory/src/task/core-test-kit.ts:649` |
| [`TASK_AGENTS`](#interface-TASK_AGENTS) | constant | ×0 | ×0 | The launches of a test task's agents. | `packages/agent-factory/src/task/core-test-kit.ts:630` |
| [`approvedPlanStore`](#interface-approvedPlanStore) | function | ×0 | ×0 | A plan store of `repo` with its plan record and `specifications` in `repo`'s brainstorm, as the approval leaves them;… | `packages/agent-factory/src/task/core-test-kit.ts:692-701` |
| [`assignAgentValues`](#interface-assignAgentValues) | function | ×0 | ×0 | Gives a pi extension in this process `values` as its agent values (an assignment file); returns the undo. | `packages/agent-factory/src/task/core-test-kit.ts:404-416` |
| [`caseDir`](#interface-caseDir) | constant | ×0 | ×0 |  | `packages/agent-factory/src/task/core-test-kit.ts:400` |
| [`commitSettings`](#interface-commitSettings) | function | ×0 | ×0 | Commits `settings` as the whole `settings` section of `factory.yaml` on `repo`'s checked-out `main`, where the factory… | `packages/agent-factory/src/task/core-test-kit.ts:533-541` |
| [`expectError`](#interface-expectError) | function | ×0 | ×0 |  | `packages/agent-factory/src/task/core-test-kit.ts:601-603` |
| [`failure`](#interface-failure) | function | ×0 | ×0 | The `FactoryError` `promise` rejects with. | `packages/agent-factory/src/task/core-test-kit.ts:592-599` |
| [`fakePiEngine`](#interface-fakePiEngine) | function | ×0 | ×0 |  | `packages/agent-factory/src/task/core-test-kit.ts:470-480` |
| [`fakeRecord`](#interface-fakeRecord) | function | ×0 | ×0 |  | `packages/agent-factory/src/task/core-test-kit.ts:611-626` |
| [`getWave`](#interface-getWave) | constant | ×0 | ×0 |  | `packages/agent-factory/src/task/core-test-kit.ts:662` |
| [`makeRepo`](#interface-makeRepo) | function | ×0 | ×0 | A repo on `main` with one commit, `factory.yaml` in it unless `withConfig` is false. | `packages/agent-factory/src/task/core-test-kit.ts:521-530` |
| [`noted`](#interface-noted) | function | ×0 | ×0 | What the fake `pi`s of this test noted of `kind`, oldest first. | `packages/agent-factory/src/task/core-test-kit.ts:352-359` |
| [`prompts`](#interface-prompts) | constant | ×0 | ×0 | The prompts the task's Pis got, oldest first. | `packages/agent-factory/src/task/core-test-kit.ts:362` |
| [`recordById`](#interface-recordById) | constant | ×0 | ×0 |  | `packages/agent-factory/src/task/core-test-kit.ts:663-667` |
| [`recordOf`](#interface-recordOf) | function | ×0 | ×0 | The record of a started task. | `packages/agent-factory/src/task/core-test-kit.ts:573-577` |
| [`registeredRepo`](#interface-registeredRepo) | function | ×0 | ×0 |  | `packages/agent-factory/src/task/core-test-kit.ts:651-655` |
| [`restingTask`](#interface-restingTask) | function | ×0 | ×0 | Starts a task and waits for its runner to leave it `blocked`. | `packages/agent-factory/src/task/core-test-kit.ts:584-589` |
| [`reviewGate`](#interface-reviewGate) | constant | ×0 | ×0 | The fake orchestrator's marker file: each turn holds until it exists (`FAKE_REVIEW_GATE`). | `packages/agent-factory/src/task/core-test-kit.ts:675` |
| [`runnerEnded`](#interface-runnerEnded) | constant | ×0 | ×0 |  | `packages/agent-factory/src/task/core-test-kit.ts:570` |
| [`runnerHolding`](#interface-runnerHolding) | function | ×0 | ×0 | Starts a runner stand-in with `id` among its arguments and hands it the `lock`, as a poke or `sendCommand` does:… | `packages/agent-factory/src/task/core-test-kit.ts:563-568` |
| [`scratch`](#interface-scratch) | constant | ×0 | ×0 |  | `packages/agent-factory/src/task/core-test-kit.ts:397` |
| [`spec`](#interface-spec) | constant | ×0 | ×0 | A wave task as `waves.start` and `waves.add` take it. | `packages/agent-factory/src/task/core-test-kit.ts:646` |
| [`startPlanStore`](#interface-startPlanStore) | function | ×0 | ×0 | A plan store of `repo` (its own brainstorm) as the approval creates it, without its plan record. | `packages/agent-factory/src/task/core-test-kit.ts:680-682` |
| [`startTask`](#interface-startTask) | function | ×0 | ×0 |  | `packages/agent-factory/src/task/core-test-kit.ts:579-581` |
| [`startWave`](#interface-startWave) | function | ×0 | ×0 |  | `packages/agent-factory/src/task/core-test-kit.ts:657-660` |
| [`stateOf`](#interface-stateOf) | constant | ×0 | ×0 |  | `packages/agent-factory/src/task/core-test-kit.ts:551` |
| [`taskEntry`](#interface-taskEntry) | constant | ×0 | ×0 | A wave task as a `tasks` event stores it: `spec` with its task id. | `packages/agent-factory/src/task/core-test-kit.ts:648` |
| [`taskId`](#interface-taskId) | constant | ×0 | ×0 |  | `packages/agent-factory/src/task/core-test-kit.ts:643` |
| [`taskOf`](#interface-taskOf) | constant | ×0 | ×0 |  | `packages/agent-factory/src/task/core-test-kit.ts:668-672` |
| [`testPath`](#interface-testPath) | constant | ×0 | ×0 | A PATH with the fake `pi` and without any directory that holds `agent-worktree`. | `packages/agent-factory/src/task/core-test-kit.ts:399` |
| [`useCoreFixture`](#interface-useCoreFixture) | function | ×0 | ×0 | Sets up the test file's fixture and registers its hooks; call once at the top of the file. | `packages/agent-factory/src/task/core-test-kit.ts:419-447` |
| [`waveId`](#interface-waveId) | constant | ×0 | ×0 | The running test's wave id of series `series` (1-9), number `n`; its task ids `taskId(n)`. | `packages/agent-factory/src/task/core-test-kit.ts:642` |
| [`writeSession`](#interface-writeSession) | function | ×0 | ×0 |  | `packages/agent-factory/src/task/core-test-kit.ts:634-639` |

<a id="interface-git"></a>

**`git`** · `packages/agent-factory/src/task/core-test-kit.ts:516-518` · function · ×2 files · ×19 uses

```ts
export function git(cwd: string, ...args: string[]): string
```

<a id="interface-removeHome"></a>

**`removeHome`** · `packages/agent-factory/src/task/core-test-kit.ts:483-508` · function · ×2 files · ×2 uses

```ts
export function removeHome(home: string): void
```

Stops every process whose command line holds `home` (a unique temporary directory), then removes it.

<a id="interface-stopPiSlotHosts"></a>

**`stopPiSlotHosts`** · `packages/agent-factory/src/task/core-test-kit.ts:450-458` · function · ×2 files · ×2 uses

```ts
export async function stopPiSlotHosts(): Promise<void>
```

Stops the host of every pi-slot of the test's home: a host keeps the environment of the case that started it.

<a id="interface-GIT_ENV"></a>

**`GIT_ENV`** · `packages/agent-factory/src/task/core-test-kit.ts:388-395` · constant · ×1 files · ×1 uses

```ts
export const GIT_ENV
```

The git identity and config every fixture runs git with.

<a id="interface-TASK_ENTRY"></a>

**`TASK_ENTRY`** · `packages/agent-factory/src/task/core-test-kit.ts:632` · constant · ×1 files · ×2 uses

```ts
export const TASK_ENTRY
```

<a id="interface-caseDigits"></a>

**`caseDigits`** · `packages/agent-factory/src/task/core-test-kit.ts:371` · constant · ×1 files · ×2 uses

```ts
export const caseDigits
```

`n` as the last group of an id: 12 digits.

<a id="interface-caseSerial"></a>

**`caseSerial`** · `packages/agent-factory/src/task/core-test-kit.ts:368` · constant · ×1 files · ×5 uses

```ts
export const caseSerial
```

The running test's serial, 1 and up; 0 outside a `caseTests` body.

<a id="interface-caseTests"></a>

**`caseTests`** · `packages/agent-factory/src/task/core-test-kit.ts:374-385` · function · ×1 files · ×2 uses

```ts
export function caseTests(setup?: () => void | Promise<void>): (name: string, body: () => unknown, timeoutMs?: number) => void
```

A `test` whose body (after `setup`, when given) runs in a scope of its own.

<a id="interface-restoreEnv"></a>

**`restoreEnv`** · `packages/agent-factory/src/task/core-test-kit.ts:511-514` · function · ×1 files · ×1 uses

```ts
export function restoreEnv(saved: NodeJS.ProcessEnv): void
```

Sets the environment back to `saved`: a variable set since is removed.

<a id="interface-until"></a>

**`until`** · `packages/agent-factory/src/task/core-test-kit.ts:543-549` · function · ×1 files · ×1 uses

```ts
export async function until(check: () => boolean | Promise<boolean>, timeoutMs = 30_000): Promise<void>
```

<a id="interface-writeFakePi"></a>

**`writeFakePi`** · `packages/agent-factory/src/task/core-test-kit.ts:345-349` · function · ×1 files · ×1 uses

```ts
export function writeFakePi(bin: string): void
```

Writes the fake `pi` into `bin` (put it first on PATH).

<a id="interface-FakePiEngine"></a>

**`FakePiEngine`** · `packages/agent-factory/src/task/core-test-kit.ts:461-468` · type · ×0 files · ×0 uses

```ts
export type FakePiEngine
```

A Pi engine on harness-bridge's fake native Pi, its agent and state dirs under a test's own dir.

<a id="interface-ID_1"></a>

**`ID_1`** · `packages/agent-factory/src/task/core-test-kit.ts:607` · constant · ×0 files · ×0 uses

```ts
export const ID_1
```

<a id="interface-ID_2"></a>

**`ID_2`** · `packages/agent-factory/src/task/core-test-kit.ts:608` · constant · ×0 files · ×0 uses

```ts
export const ID_2
```

<a id="interface-ID_3"></a>

**`ID_3`** · `packages/agent-factory/src/task/core-test-kit.ts:609` · constant · ×0 files · ×0 uses

```ts
export const ID_3
```

<a id="interface-Listing"></a>

**`Listing`** · `packages/agent-factory/src/task/core-test-kit.ts:677` · type · ×0 files · ×0 uses

```ts
export type Listing
```

<a id="interface-RUN"></a>

**`RUN`** · `packages/agent-factory/src/task/core-test-kit.ts:606` · constant · ×0 files · ×0 uses

```ts
export const RUN
```

Part of every fixed id and session id here: a concurrent test run (another worktree) never matches these runners.

<a id="interface-SeededSpecification"></a>

**`SeededSpecification`** · `packages/agent-factory/src/task/core-test-kit.ts:685` · type · ×0 files · ×0 uses

```ts
export type SeededSpecification
```

The fields of a seeded specification record; the record's defaults for the others (`repo` "": the brainstorm's own).

<a id="interface-TAG"></a>

**`TAG`** · `packages/agent-factory/src/task/core-test-kit.ts:649` · constant · ×0 files · ×0 uses

```ts
export const TAG
```

<a id="interface-TASK_AGENTS"></a>

**`TASK_AGENTS`** · `packages/agent-factory/src/task/core-test-kit.ts:630` · constant · ×0 files · ×0 uses

```ts
export const TASK_AGENTS: TaskAgents
```

The launches of a test task's agents.

<a id="interface-approvedPlanStore"></a>

**`approvedPlanStore`** · `packages/agent-factory/src/task/core-test-kit.ts:692-701` · function · ×0 files · ×0 uses

```ts
export async function approvedPlanStore(repo: string, specifications: SeededSpecification[] = []): Promise<{ plan: PlanState; planId: string; specificationIds: string[] }>
```

A plan store of `repo` with its plan record and `specifications` in `repo`'s brainstorm, as the approval leaves them;
`specificationIds` in the order given. Without specifications the record is unapproved: the approval refuses an
approved plan without any, and a final wave runs the approval (`landFinishedPlan`), which would note that refusal.

<a id="interface-assignAgentValues"></a>

**`assignAgentValues`** · `packages/agent-factory/src/task/core-test-kit.ts:404-416` · function · ×0 files · ×0 uses

```ts
export function assignAgentValues(values: Record<string, string>): () => void
```

Gives a pi extension in this process `values` as its agent values (an assignment file); returns the undo.

<a id="interface-caseDir"></a>

**`caseDir`** · `packages/agent-factory/src/task/core-test-kit.ts:400` · constant · ×0 files · ×0 uses

```ts
export let caseDir: string
```

<a id="interface-commitSettings"></a>

**`commitSettings`** · `packages/agent-factory/src/task/core-test-kit.ts:533-541` · function · ×0 files · ×0 uses

```ts
export function commitSettings(repo: string, settings: StoredSettings): void
```

Commits `settings` as the whole `settings` section of `factory.yaml` on `repo`'s checked-out `main`, where the factory reads it.

<a id="interface-expectError"></a>

**`expectError`** · `packages/agent-factory/src/task/core-test-kit.ts:601-603` · function · ×0 files · ×0 uses

```ts
export async function expectError(promise: Promise<unknown>, code: FactoryError["code"]): Promise<void>
```

<a id="interface-failure"></a>

**`failure`** · `packages/agent-factory/src/task/core-test-kit.ts:592-599` · function · ×0 files · ×0 uses

```ts
export async function failure(promise: Promise<unknown>): Promise<FactoryError>
```

The `FactoryError` `promise` rejects with.

<a id="interface-fakePiEngine"></a>

**`fakePiEngine`** · `packages/agent-factory/src/task/core-test-kit.ts:470-480` · function · ×0 files · ×0 uses

```ts
export function fakePiEngine(dir: string): FakePiEngine
```

<a id="interface-fakeRecord"></a>

**`fakeRecord`** · `packages/agent-factory/src/task/core-test-kit.ts:611-626` · function · ×0 files · ×0 uses

```ts
export function fakeRecord(id: string, repo: string): TaskRecord
```

<a id="interface-getWave"></a>

**`getWave`** · `packages/agent-factory/src/task/core-test-kit.ts:662` · constant · ×0 files · ×0 uses

```ts
export const getWave
```

<a id="interface-makeRepo"></a>

**`makeRepo`** · `packages/agent-factory/src/task/core-test-kit.ts:521-530` · function · ×0 files · ×0 uses

```ts
export function makeRepo(withConfig = true, name = "repo"): string
```

A repo on `main` with one commit, `factory.yaml` in it unless `withConfig` is false.

<a id="interface-noted"></a>

**`noted`** · `packages/agent-factory/src/task/core-test-kit.ts:352-359` · function · ×0 files · ×0 uses

```ts
export function noted<T = unknown>(kind: string): T[]
```

What the fake `pi`s of this test noted of `kind`, oldest first.

<a id="interface-prompts"></a>

**`prompts`** · `packages/agent-factory/src/task/core-test-kit.ts:362` · constant · ×0 files · ×0 uses

```ts
export const prompts
```

The prompts the task's Pis got, oldest first.

<a id="interface-recordById"></a>

**`recordById`** · `packages/agent-factory/src/task/core-test-kit.ts:663-667` · constant · ×0 files · ×0 uses

```ts
export const recordById
```

<a id="interface-recordOf"></a>

**`recordOf`** · `packages/agent-factory/src/task/core-test-kit.ts:573-577` · function · ×0 files · ×0 uses

```ts
export async function recordOf(view: TaskView): Promise<TaskRecord>
```

The record of a started task.

<a id="interface-registeredRepo"></a>

**`registeredRepo`** · `packages/agent-factory/src/task/core-test-kit.ts:651-655` · function · ×0 files · ×0 uses

```ts
export async function registeredRepo(withConfig = true): Promise<string>
```

<a id="interface-restingTask"></a>

**`restingTask`** · `packages/agent-factory/src/task/core-test-kit.ts:584-589` · function · ×0 files · ×0 uses

```ts
export async function restingTask(repo: string): Promise<TaskRecord>
```

Starts a task and waits for its runner to leave it `blocked`.

<a id="interface-reviewGate"></a>

**`reviewGate`** · `packages/agent-factory/src/task/core-test-kit.ts:675` · constant · ×0 files · ×0 uses

```ts
export const reviewGate
```

The fake orchestrator's marker file: each turn holds until it exists (`FAKE_REVIEW_GATE`).

<a id="interface-runnerEnded"></a>

**`runnerEnded`** · `packages/agent-factory/src/task/core-test-kit.ts:570` · constant · ×0 files · ×0 uses

```ts
export const runnerEnded
```

<a id="interface-runnerHolding"></a>

**`runnerHolding`** · `packages/agent-factory/src/task/core-test-kit.ts:563-568` · function · ×0 files · ×0 uses

```ts
export async function runnerHolding(lock: string, id: string, env: Record<string, string | undefined>): Promise<Bun.Subprocess>
```

Starts a runner stand-in with `id` among its arguments and hands it the `lock`, as a poke or `sendCommand` does:
`liveWaveRunners` or `liveRunners` finds it. It ends once `$FAKE_RUNNER_END` exists, sending nothing.

<a id="interface-scratch"></a>

**`scratch`** · `packages/agent-factory/src/task/core-test-kit.ts:397` · constant · ×0 files · ×0 uses

```ts
export let scratch: string
```

<a id="interface-spec"></a>

**`spec`** · `packages/agent-factory/src/task/core-test-kit.ts:646` · constant · ×0 files · ×0 uses

```ts
export const spec
```

A wave task as `waves.start` and `waves.add` take it.

<a id="interface-startPlanStore"></a>

**`startPlanStore`** · `packages/agent-factory/src/task/core-test-kit.ts:680-682` · function · ×0 files · ×0 uses

```ts
export async function startPlanStore(repo: string): Promise<PlanState>
```

A plan store of `repo` (its own brainstorm) as the approval creates it, without its plan record.

<a id="interface-startTask"></a>

**`startTask`** · `packages/agent-factory/src/task/core-test-kit.ts:579-581` · function · ×0 files · ×0 uses

```ts
export async function startTask(repo: string, title = "feat: add b"): Promise<TaskRecord>
```

<a id="interface-startWave"></a>

**`startWave`** · `packages/agent-factory/src/task/core-test-kit.ts:657-660` · function · ×0 files · ×0 uses

```ts
export async function startWave(repo: string, tasks: unknown, extra: Record<string, unknown> = {}): Promise<WaveView>
```

<a id="interface-stateOf"></a>

**`stateOf`** · `packages/agent-factory/src/task/core-test-kit.ts:551` · constant · ×0 files · ×0 uses

```ts
export const stateOf
```

<a id="interface-taskEntry"></a>

**`taskEntry`** · `packages/agent-factory/src/task/core-test-kit.ts:648` · constant · ×0 files · ×0 uses

```ts
export const taskEntry
```

A wave task as a `tasks` event stores it: `spec` with its task id.

<a id="interface-taskId"></a>

**`taskId`** · `packages/agent-factory/src/task/core-test-kit.ts:643` · constant · ×0 files · ×0 uses

```ts
export const taskId
```

<a id="interface-taskOf"></a>

**`taskOf`** · `packages/agent-factory/src/task/core-test-kit.ts:668-672` · constant · ×0 files · ×0 uses

```ts
export const taskOf
```

<a id="interface-testPath"></a>

**`testPath`** · `packages/agent-factory/src/task/core-test-kit.ts:399` · constant · ×0 files · ×0 uses

```ts
export let testPath: string
```

A PATH with the fake `pi` and without any directory that holds `agent-worktree`.

<a id="interface-useCoreFixture"></a>

**`useCoreFixture`** · `packages/agent-factory/src/task/core-test-kit.ts:419-447` · function · ×0 files · ×0 uses

```ts
export function useCoreFixture(): void
```

Sets up the test file's fixture and registers its hooks; call once at the top of the file.

<a id="interface-waveId"></a>

**`waveId`** · `packages/agent-factory/src/task/core-test-kit.ts:642` · constant · ×0 files · ×0 uses

```ts
export const waveId
```

The running test's wave id of series `series` (1-9), number `n`; its task ids `taskId(n)`.

<a id="interface-writeSession"></a>

**`writeSession`** · `packages/agent-factory/src/task/core-test-kit.ts:634-639` · function · ×0 files · ×0 uses

```ts
export function writeSession(record: TaskRecord, entries: object[]): string
```
