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
- Stopping the tool server of the test's home, for tests whose agents run as threads
- The messages a thread coder took (`messagesTaken`) and the state folder of a leased slot

Invariants:
- The fixture is set up once at the top of a test file; the helpers are called only inside its tests
- Wave runners are stopped before task runners, else they would start tasks during the teardown
- The setup of a copied repository leaves no linked worktree and no absolute path behind: the copy lies elsewhere
- The key of a copied repository names its whole content: files that run in one process share the originals

State:
- Module variables hold the running file's scratch dir, case dir and PATH, and for the whole process the folders of the repositories it copies
- The log of notes lies in the case dir and is named by `FAKE_PI_LOG`
- The test's machine file is named by `GIGACHAD_MACHINE_FILE` in the process environment

Facts:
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
- [`packages/agent-factory/src/base/engine.ts`](../base/engine.ts.md)
- [`packages/agent-factory/src/base/home.ts`](../base/home.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](../base/lock.ts.md)
- [`packages/agent-factory/src/base/release-roots.ts`](../base/release-roots.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](../base/settings.ts.md)
- [`packages/agent-factory/src/base/spawn.ts`](../base/spawn.ts.md)
- [`packages/agent-factory/src/core.ts`](../core.ts.md)
- [`packages/agent-factory/src/plan/brainstorm.ts`](../plan/brainstorm.ts.md)
- [`packages/agent-factory/src/plan/plan-store.ts`](../plan/plan-store.ts.md)
- [`packages/agent-factory/src/pool/pi-slots.ts`](../pool/pi-slots.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](launch.ts.md)
- [`packages/agent-factory/src/task/session-inbox.ts`](session-inbox.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](tasks.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)
- [`packages/harness-bridge/src/pi/client.ts`](../../../harness-bridge/src/pi/client.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-test-kit.ts`](../actions/actions-test-kit.ts.md)
- [`packages/agent-factory/src/agents/scout-test-kit.ts`](../agents/scout-test-kit.ts.md)
- [`packages/agent-factory/src/central/central-test-kit.ts`](../central/central-test-kit.ts.md)
- [`packages/agent-factory/src/scenarios/scenario-kit.ts`](../scenarios/scenario-kit.ts.md)
- [`packages/agent-factory/src/wave/in-process-agents-test-kit.ts`](../wave/in-process-agents-test-kit.ts.md)
- [`packages/agent-factory/src/wave/wave-test-kit.ts`](../wave/wave-test-kit.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`git`](#interface-git) | function | ×3 | ×26 |  | `packages/agent-factory/src/task/core-test-kit.ts:269-271` |
| [`TASK_ENTRY`](#interface-TASK_ENTRY) | constant | ×2 | ×3 |  | `packages/agent-factory/src/task/core-test-kit.ts:426` |
| [`removeHome`](#interface-removeHome) | function | ×2 | ×2 | Stops every process whose command line holds `home` (a unique temporary directory), then removes it. | `packages/agent-factory/src/task/core-test-kit.ts:236-261` |
| [`restoreEnv`](#interface-restoreEnv) | function | ×2 | ×2 | Sets the environment back to `saved`: a variable set since is removed. | `packages/agent-factory/src/task/core-test-kit.ts:264-267` |
| [`stopToolServer`](#interface-stopToolServer) | function | ×2 | ×2 | Stops the tool server of the test's home, which outlives the runners that started it. | `packages/agent-factory/src/task/core-test-kit.ts:184-189` |
| [`until`](#interface-until) | function | ×2 | ×2 |  | `packages/agent-factory/src/task/core-test-kit.ts:320-326` |
| [`FakePiEngine`](#interface-FakePiEngine) | type | ×1 | ×1 | A Pi engine on harness-bridge's fake native Pi, its agent and state dirs under a test's own dir. | `packages/agent-factory/src/task/core-test-kit.ts:199-206` |
| [`GIT_ENV`](#interface-GIT_ENV) | constant | ×1 | ×3 | The git identity and config every fixture runs git with. | `packages/agent-factory/src/task/core-test-kit.ts:97-104` |
| [`caseDigits`](#interface-caseDigits) | constant | ×1 | ×2 | `n` as the last group of an id: 12 digits. | `packages/agent-factory/src/task/core-test-kit.ts:80` |
| [`caseSerial`](#interface-caseSerial) | constant | ×1 | ×5 | The running test's serial, 1 and up; 0 outside a `caseTests` body. | `packages/agent-factory/src/task/core-test-kit.ts:77` |
| [`caseTests`](#interface-caseTests) | function | ×1 | ×2 | A `test` whose body (after `setup`, when given) runs in a scope of its own. | `packages/agent-factory/src/task/core-test-kit.ts:83-94` |
| [`commitSettings`](#interface-commitSettings) | function | ×1 | ×1 | Commits `settings` as the whole `settings` section of `factory.yaml` on `repo`'s checked-out `main`, where the factory… | `packages/agent-factory/src/task/core-test-kit.ts:310-318` |
| [`copyRepoTemplate`](#interface-copyRepoTemplate) | function | ×1 | ×1 | Makes `repo` as `build` does, which gets an empty repo with `main` unborn. The process's first call per `key` builds,… | `packages/agent-factory/src/task/core-test-kit.ts:281-295` |
| [`fakePiEngine`](#interface-fakePiEngine) | function | ×1 | ×1 |  | `packages/agent-factory/src/task/core-test-kit.ts:208-218` |
| [`fakeRecord`](#interface-fakeRecord) | function | ×1 | ×1 |  | `packages/agent-factory/src/task/core-test-kit.ts:405-420` |
| [`noted`](#interface-noted) | function | ×1 | ×3 | What the played agents and stand-in runners of this test noted of `kind` (`$FAKE_PI_LOG`), oldest first. | `packages/agent-factory/src/task/core-test-kit.ts:61-68` |
| [`scratch`](#interface-scratch) | constant | ×1 | ×1 |  | `packages/agent-factory/src/task/core-test-kit.ts:106` |
| [`setMachine`](#interface-setMachine) | function | ×1 | ×1 | Points this process and what it starts to a machine file in `dir` that holds `settings`, with `TEST_FOLDERS` pi-slots… | `packages/agent-factory/src/task/core-test-kit.ts:131-134` |
| [`startPlanStore`](#interface-startPlanStore) | function | ×1 | ×1 | A plan store of `repo` (its own brainstorm) as the approval creates it, without its plan record. | `packages/agent-factory/src/task/core-test-kit.ts:474-476` |
| [`stateEntry`](#interface-stateEntry) | constant | ×1 | ×2 | The state entry of a written session: `gates` is why a started task is left `blocked`. | `packages/agent-factory/src/task/core-test-kit.ts:368` |
| [`writeSession`](#interface-writeSession) | function | ×1 | ×1 |  | `packages/agent-factory/src/task/core-test-kit.ts:428-433` |
| [`ID_1`](#interface-ID_1) | constant | ×0 | ×0 |  | `packages/agent-factory/src/task/core-test-kit.ts:402` |
| [`ID_2`](#interface-ID_2) | constant | ×0 | ×0 |  | `packages/agent-factory/src/task/core-test-kit.ts:403` |
| [`Listing`](#interface-Listing) | type | ×0 | ×0 |  | `packages/agent-factory/src/task/core-test-kit.ts:471` |
| [`RUN`](#interface-RUN) | constant | ×0 | ×0 | Part of every fixed id and session id here: a concurrent test run (another worktree) never matches these runners. | `packages/agent-factory/src/task/core-test-kit.ts:401` |
| [`SeededSpecification`](#interface-SeededSpecification) | type | ×0 | ×0 | The fields of a seeded specification record; the record's defaults for the others (`repo` "": the brainstorm's own). | `packages/agent-factory/src/task/core-test-kit.ts:479` |
| [`TAG`](#interface-TAG) | constant | ×0 | ×0 |  | `packages/agent-factory/src/task/core-test-kit.ts:443` |
| [`TASK_AGENTS`](#interface-TASK_AGENTS) | constant | ×0 | ×0 | The launches of a test task's agents. | `packages/agent-factory/src/task/core-test-kit.ts:424` |
| [`approvedPlanStore`](#interface-approvedPlanStore) | function | ×0 | ×0 | A plan store of `repo` with its plan record and `specifications` in `repo`'s brainstorm, as the approval leaves them;… | `packages/agent-factory/src/task/core-test-kit.ts:486-495` |
| [`assignAgentValues`](#interface-assignAgentValues) | function | ×0 | ×0 | Gives a pi extension in this process `values` as its agent values (an assignment file); returns the undo. | `packages/agent-factory/src/task/core-test-kit.ts:113-125` |
| [`caseDir`](#interface-caseDir) | constant | ×0 | ×0 |  | `packages/agent-factory/src/task/core-test-kit.ts:109` |
| [`expectError`](#interface-expectError) | function | ×0 | ×0 |  | `packages/agent-factory/src/task/core-test-kit.ts:396-398` |
| [`failure`](#interface-failure) | function | ×0 | ×0 | The `FactoryError` `promise` rejects with. | `packages/agent-factory/src/task/core-test-kit.ts:387-394` |
| [`folderStateDir`](#interface-folderStateDir) | function | ×0 | ×0 | The state folder of the pi-slot or reading folder `slot`, beside its `slot.json`. | `packages/agent-factory/src/task/core-test-kit.ts:192-196` |
| [`getWave`](#interface-getWave) | constant | ×0 | ×0 |  | `packages/agent-factory/src/task/core-test-kit.ts:456` |
| [`hangingThread`](#interface-hangingThread) | function | ×0 | ×0 | Gives `session` a thread on the configured engine whose turn ran one tool and then hangs; answers the time of its last… | `packages/agent-factory/src/task/core-test-kit.ts:221-233` |
| [`makeCurrentRelease`](#interface-makeCurrentRelease) | function | ×0 | ×0 | Makes the release `commit` (40 hex) in the case's factory home and points `current` at it; answers its factory root.… | `packages/agent-factory/src/task/core-test-kit.ts:172-181` |
| [`makeRepo`](#interface-makeRepo) | function | ×0 | ×0 | A repo on `main` with one commit, `factory.yaml` in it unless `withConfig` is false. | `packages/agent-factory/src/task/core-test-kit.ts:298-307` |
| [`messagesTaken`](#interface-messagesTaken) | function | ×0 | ×0 | The messages the task's coder took, as its session records them, oldest first. | `packages/agent-factory/src/task/core-test-kit.ts:351-354` |
| [`prompts`](#interface-prompts) | constant | ×0 | ×0 | The prompts the stand-in task runners got, oldest first. | `packages/agent-factory/src/task/core-test-kit.ts:71` |
| [`recordById`](#interface-recordById) | constant | ×0 | ×0 |  | `packages/agent-factory/src/task/core-test-kit.ts:457-461` |
| [`recordOf`](#interface-recordOf) | function | ×0 | ×0 | The record of a started task. | `packages/agent-factory/src/task/core-test-kit.ts:357-361` |
| [`registeredRepo`](#interface-registeredRepo) | function | ×0 | ×0 |  | `packages/agent-factory/src/task/core-test-kit.ts:445-449` |
| [`reviewGate`](#interface-reviewGate) | constant | ×0 | ×0 | The fake orchestrator's marker file: each turn holds until it exists (`FAKE_REVIEW_GATE`). | `packages/agent-factory/src/task/core-test-kit.ts:469` |
| [`runnerEnded`](#interface-runnerEnded) | constant | ×0 | ×0 |  | `packages/agent-factory/src/task/core-test-kit.ts:348` |
| [`runnerHolding`](#interface-runnerHolding) | function | ×0 | ×0 | Starts a runner stand-in with `id` among its arguments and hands it the `lock`, as a poke or `sendCommand` does:… | `packages/agent-factory/src/task/core-test-kit.ts:341-346` |
| [`spec`](#interface-spec) | constant | ×0 | ×0 | A wave task as `waves.start` and `waves.add` take it. | `packages/agent-factory/src/task/core-test-kit.ts:440` |
| [`startTask`](#interface-startTask) | function | ×0 | ×0 |  | `packages/agent-factory/src/task/core-test-kit.ts:363-365` |
| [`startWave`](#interface-startWave) | function | ×0 | ×0 |  | `packages/agent-factory/src/task/core-test-kit.ts:451-454` |
| [`stateOf`](#interface-stateOf) | constant | ×0 | ×0 |  | `packages/agent-factory/src/task/core-test-kit.ts:328` |
| [`taskEntry`](#interface-taskEntry) | constant | ×0 | ×0 | A wave task as a `tasks` event stores it: `spec` with its task id. | `packages/agent-factory/src/task/core-test-kit.ts:442` |
| [`taskId`](#interface-taskId) | constant | ×0 | ×0 |  | `packages/agent-factory/src/task/core-test-kit.ts:437` |
| [`taskOf`](#interface-taskOf) | constant | ×0 | ×0 |  | `packages/agent-factory/src/task/core-test-kit.ts:462-466` |
| [`testPath`](#interface-testPath) | constant | ×0 | ×0 | A PATH without any directory that holds `agent-worktree`. | `packages/agent-factory/src/task/core-test-kit.ts:108` |
| [`useCoreFixture`](#interface-useCoreFixture) | function | ×0 | ×0 | Sets up the test file's fixture and registers its hooks; call once at the top of the file. | `packages/agent-factory/src/task/core-test-kit.ts:137-163` |
| [`waveId`](#interface-waveId) | constant | ×0 | ×0 | The running test's wave id of series `series` (1-9), number `n`; its task ids `taskId(n)`. | `packages/agent-factory/src/task/core-test-kit.ts:436` |
| [`writeRestingTask`](#interface-writeRestingTask) | function | ×0 | ×0 | Writes a task as an ended runner left it, no process started: its branch at `main`, its session in `state` (`running`:… | `packages/agent-factory/src/task/core-test-kit.ts:374-384` |

<a id="interface-git"></a>

**`git`** · `packages/agent-factory/src/task/core-test-kit.ts:269-271` · function · ×3 files · ×26 uses

```ts
export function git(cwd: string, ...args: string[]): string
```

<a id="interface-TASK_ENTRY"></a>

**`TASK_ENTRY`** · `packages/agent-factory/src/task/core-test-kit.ts:426` · constant · ×2 files · ×3 uses

```ts
export const TASK_ENTRY
```

<a id="interface-removeHome"></a>

**`removeHome`** · `packages/agent-factory/src/task/core-test-kit.ts:236-261` · function · ×2 files · ×2 uses

```ts
export function removeHome(home: string): void
```

Stops every process whose command line holds `home` (a unique temporary directory), then removes it.

<a id="interface-restoreEnv"></a>

**`restoreEnv`** · `packages/agent-factory/src/task/core-test-kit.ts:264-267` · function · ×2 files · ×2 uses

```ts
export function restoreEnv(saved: NodeJS.ProcessEnv): void
```

Sets the environment back to `saved`: a variable set since is removed.

<a id="interface-stopToolServer"></a>

**`stopToolServer`** · `packages/agent-factory/src/task/core-test-kit.ts:184-189` · function · ×2 files · ×2 uses

```ts
export async function stopToolServer(): Promise<void>
```

Stops the tool server of the test's home, which outlives the runners that started it.

<a id="interface-until"></a>

**`until`** · `packages/agent-factory/src/task/core-test-kit.ts:320-326` · function · ×2 files · ×2 uses

```ts
export async function until(check: () => boolean | Promise<boolean>, timeoutMs = 30_000): Promise<void>
```

<a id="interface-FakePiEngine"></a>

**`FakePiEngine`** · `packages/agent-factory/src/task/core-test-kit.ts:199-206` · type · ×1 files · ×1 uses

```ts
export type FakePiEngine
```

A Pi engine on harness-bridge's fake native Pi, its agent and state dirs under a test's own dir.

<a id="interface-GIT_ENV"></a>

**`GIT_ENV`** · `packages/agent-factory/src/task/core-test-kit.ts:97-104` · constant · ×1 files · ×3 uses

```ts
export const GIT_ENV
```

The git identity and config every fixture runs git with.

<a id="interface-caseDigits"></a>

**`caseDigits`** · `packages/agent-factory/src/task/core-test-kit.ts:80` · constant · ×1 files · ×2 uses

```ts
export const caseDigits
```

`n` as the last group of an id: 12 digits.

<a id="interface-caseSerial"></a>

**`caseSerial`** · `packages/agent-factory/src/task/core-test-kit.ts:77` · constant · ×1 files · ×5 uses

```ts
export const caseSerial
```

The running test's serial, 1 and up; 0 outside a `caseTests` body.

<a id="interface-caseTests"></a>

**`caseTests`** · `packages/agent-factory/src/task/core-test-kit.ts:83-94` · function · ×1 files · ×2 uses

```ts
export function caseTests(setup?: () => void | Promise<void>): (name: string, body: () => unknown, timeoutMs?: number) => void
```

A `test` whose body (after `setup`, when given) runs in a scope of its own.

<a id="interface-commitSettings"></a>

**`commitSettings`** · `packages/agent-factory/src/task/core-test-kit.ts:310-318` · function · ×1 files · ×1 uses

```ts
export function commitSettings(repo: string, settings: StoredSettings): void
```

Commits `settings` as the whole `settings` section of `factory.yaml` on `repo`'s checked-out `main`, where the factory reads it.

<a id="interface-copyRepoTemplate"></a>

**`copyRepoTemplate`** · `packages/agent-factory/src/task/core-test-kit.ts:281-295` · function · ×1 files · ×1 uses

```ts
export function copyRepoTemplate(repo: string, key: string, build: (template: string) => void): void
```

Makes `repo` as `build` does, which gets an empty repo with `main` unborn. The process's first call per `key` builds,
so a key names the whole content; each repo is a copy of its own. `build` leaves no linked worktree and no absolute
path behind: the copy lies elsewhere.

<a id="interface-fakePiEngine"></a>

**`fakePiEngine`** · `packages/agent-factory/src/task/core-test-kit.ts:208-218` · function · ×1 files · ×1 uses

```ts
export function fakePiEngine(dir: string): FakePiEngine
```

<a id="interface-fakeRecord"></a>

**`fakeRecord`** · `packages/agent-factory/src/task/core-test-kit.ts:405-420` · function · ×1 files · ×1 uses

```ts
export function fakeRecord(id: string, repo: string): TaskRecord
```

<a id="interface-noted"></a>

**`noted`** · `packages/agent-factory/src/task/core-test-kit.ts:61-68` · function · ×1 files · ×3 uses

```ts
export function noted<T = unknown>(kind: string): T[]
```

What the played agents and stand-in runners of this test noted of `kind` (`$FAKE_PI_LOG`), oldest first.

<a id="interface-scratch"></a>

**`scratch`** · `packages/agent-factory/src/task/core-test-kit.ts:106` · constant · ×1 files · ×1 uses

```ts
export let scratch: string
```

<a id="interface-setMachine"></a>

**`setMachine`** · `packages/agent-factory/src/task/core-test-kit.ts:131-134` · function · ×1 files · ×1 uses

```ts
export function setMachine(settings: Partial<MachineSettings>, dir = caseDir): void
```

Points this process and what it starts to a machine file in `dir` that holds `settings`, with `TEST_FOLDERS` pi-slots unless they say otherwise.

<a id="interface-startPlanStore"></a>

**`startPlanStore`** · `packages/agent-factory/src/task/core-test-kit.ts:474-476` · function · ×1 files · ×1 uses

```ts
export async function startPlanStore(repo: string): Promise<PlanState>
```

A plan store of `repo` (its own brainstorm) as the approval creates it, without its plan record.

<a id="interface-stateEntry"></a>

**`stateEntry`** · `packages/agent-factory/src/task/core-test-kit.ts:368` · constant · ×1 files · ×2 uses

```ts
export const stateEntry
```

The state entry of a written session: `gates` is why a started task is left `blocked`.

<a id="interface-writeSession"></a>

**`writeSession`** · `packages/agent-factory/src/task/core-test-kit.ts:428-433` · function · ×1 files · ×1 uses

```ts
export function writeSession(record: TaskRecord, entries: object[]): string
```

<a id="interface-ID_1"></a>

**`ID_1`** · `packages/agent-factory/src/task/core-test-kit.ts:402` · constant · ×0 files · ×0 uses

```ts
export const ID_1
```

<a id="interface-ID_2"></a>

**`ID_2`** · `packages/agent-factory/src/task/core-test-kit.ts:403` · constant · ×0 files · ×0 uses

```ts
export const ID_2
```

<a id="interface-Listing"></a>

**`Listing`** · `packages/agent-factory/src/task/core-test-kit.ts:471` · type · ×0 files · ×0 uses

```ts
export type Listing
```

<a id="interface-RUN"></a>

**`RUN`** · `packages/agent-factory/src/task/core-test-kit.ts:401` · constant · ×0 files · ×0 uses

```ts
export const RUN
```

Part of every fixed id and session id here: a concurrent test run (another worktree) never matches these runners.

<a id="interface-SeededSpecification"></a>

**`SeededSpecification`** · `packages/agent-factory/src/task/core-test-kit.ts:479` · type · ×0 files · ×0 uses

```ts
export type SeededSpecification
```

The fields of a seeded specification record; the record's defaults for the others (`repo` "": the brainstorm's own).

<a id="interface-TAG"></a>

**`TAG`** · `packages/agent-factory/src/task/core-test-kit.ts:443` · constant · ×0 files · ×0 uses

```ts
export const TAG
```

<a id="interface-TASK_AGENTS"></a>

**`TASK_AGENTS`** · `packages/agent-factory/src/task/core-test-kit.ts:424` · constant · ×0 files · ×0 uses

```ts
export const TASK_AGENTS: TaskAgents
```

The launches of a test task's agents.

<a id="interface-approvedPlanStore"></a>

**`approvedPlanStore`** · `packages/agent-factory/src/task/core-test-kit.ts:486-495` · function · ×0 files · ×0 uses

```ts
export async function approvedPlanStore(repo: string, specifications: SeededSpecification[] = []): Promise<{ plan: PlanState; planId: string; specificationIds: string[] }>
```

A plan store of `repo` with its plan record and `specifications` in `repo`'s brainstorm, as the approval leaves them;
`specificationIds` in the order given. Without specifications the record is unapproved: the approval refuses an
approved plan without any, and a final wave runs the approval (`landFinishedPlan`), which would note that refusal.

<a id="interface-assignAgentValues"></a>

**`assignAgentValues`** · `packages/agent-factory/src/task/core-test-kit.ts:113-125` · function · ×0 files · ×0 uses

```ts
export function assignAgentValues(values: Record<string, string>): () => void
```

Gives a pi extension in this process `values` as its agent values (an assignment file); returns the undo.

<a id="interface-caseDir"></a>

**`caseDir`** · `packages/agent-factory/src/task/core-test-kit.ts:109` · constant · ×0 files · ×0 uses

```ts
export let caseDir: string
```

<a id="interface-expectError"></a>

**`expectError`** · `packages/agent-factory/src/task/core-test-kit.ts:396-398` · function · ×0 files · ×0 uses

```ts
export async function expectError(promise: Promise<unknown>, code: FactoryError["code"]): Promise<void>
```

<a id="interface-failure"></a>

**`failure`** · `packages/agent-factory/src/task/core-test-kit.ts:387-394` · function · ×0 files · ×0 uses

```ts
export async function failure(promise: Promise<unknown>): Promise<FactoryError>
```

The `FactoryError` `promise` rejects with.

<a id="interface-folderStateDir"></a>

**`folderStateDir`** · `packages/agent-factory/src/task/core-test-kit.ts:192-196` · function · ×0 files · ×0 uses

```ts
export function folderStateDir(slot: PiSlot): string
```

The state folder of the pi-slot or reading folder `slot`, beside its `slot.json`.

<a id="interface-getWave"></a>

**`getWave`** · `packages/agent-factory/src/task/core-test-kit.ts:456` · constant · ×0 files · ×0 uses

```ts
export const getWave
```

<a id="interface-hangingThread"></a>

**`hangingThread`** · `packages/agent-factory/src/task/core-test-kit.ts:221-233` · function · ×0 files · ×0 uses

```ts
export async function hangingThread(session: AgentSession): Promise<string>
```

Gives `session` a thread on the configured engine whose turn ran one tool and then hangs; answers the time of its last item.

<a id="interface-makeCurrentRelease"></a>

**`makeCurrentRelease`** · `packages/agent-factory/src/task/core-test-kit.ts:172-181` · function · ×0 files · ×0 uses

```ts
export function makeCurrentRelease(commit: string): string
```

Makes the release `commit` (40 hex) in the case's factory home and points `current` at it; answers its factory root.
Its package is a copy, free to be broken by a test; the packages it depends on are the checkout's own.

<a id="interface-makeRepo"></a>

**`makeRepo`** · `packages/agent-factory/src/task/core-test-kit.ts:298-307` · function · ×0 files · ×0 uses

```ts
export function makeRepo(withConfig = true, name = "repo"): string
```

A repo on `main` with one commit, `factory.yaml` in it unless `withConfig` is false.

<a id="interface-messagesTaken"></a>

**`messagesTaken`** · `packages/agent-factory/src/task/core-test-kit.ts:351-354` · function · ×0 files · ×0 uses

```ts
export async function messagesTaken({ sessionDir, sessionId }: TaskRecord): Promise<string[]>
```

The messages the task's coder took, as its session records them, oldest first.

<a id="interface-prompts"></a>

**`prompts`** · `packages/agent-factory/src/task/core-test-kit.ts:71` · constant · ×0 files · ×0 uses

```ts
export const prompts
```

The prompts the stand-in task runners got, oldest first.

<a id="interface-recordById"></a>

**`recordById`** · `packages/agent-factory/src/task/core-test-kit.ts:457-461` · constant · ×0 files · ×0 uses

```ts
export const recordById
```

<a id="interface-recordOf"></a>

**`recordOf`** · `packages/agent-factory/src/task/core-test-kit.ts:357-361` · function · ×0 files · ×0 uses

```ts
export async function recordOf(view: TaskView): Promise<TaskRecord>
```

The record of a started task.

<a id="interface-registeredRepo"></a>

**`registeredRepo`** · `packages/agent-factory/src/task/core-test-kit.ts:445-449` · function · ×0 files · ×0 uses

```ts
export async function registeredRepo(withConfig = true): Promise<string>
```

<a id="interface-reviewGate"></a>

**`reviewGate`** · `packages/agent-factory/src/task/core-test-kit.ts:469` · constant · ×0 files · ×0 uses

```ts
export const reviewGate
```

The fake orchestrator's marker file: each turn holds until it exists (`FAKE_REVIEW_GATE`).

<a id="interface-runnerEnded"></a>

**`runnerEnded`** · `packages/agent-factory/src/task/core-test-kit.ts:348` · constant · ×0 files · ×0 uses

```ts
export const runnerEnded
```

<a id="interface-runnerHolding"></a>

**`runnerHolding`** · `packages/agent-factory/src/task/core-test-kit.ts:341-346` · function · ×0 files · ×0 uses

```ts
export async function runnerHolding(lock: string, id: string, env: Record<string, string | undefined>, script = RUNNER_STAND_IN): Promise<Bun.Subprocess>
```

Starts a runner stand-in with `id` among its arguments and hands it the `lock`, as a poke or `sendCommand` does:
`liveWaveRunners` or `liveRunners` finds it. It ends once `$FAKE_RUNNER_END` exists, sending nothing, or runs the
given `script` (`bun -e`) instead.

<a id="interface-spec"></a>

**`spec`** · `packages/agent-factory/src/task/core-test-kit.ts:440` · constant · ×0 files · ×0 uses

```ts
export const spec
```

A wave task as `waves.start` and `waves.add` take it.

<a id="interface-startTask"></a>

**`startTask`** · `packages/agent-factory/src/task/core-test-kit.ts:363-365` · function · ×0 files · ×0 uses

```ts
export async function startTask(repo: string, title = "feat: add b"): Promise<TaskRecord>
```

<a id="interface-startWave"></a>

**`startWave`** · `packages/agent-factory/src/task/core-test-kit.ts:451-454` · function · ×0 files · ×0 uses

```ts
export async function startWave(repo: string, tasks: unknown, extra: Record<string, unknown> = {}): Promise<WaveView>
```

<a id="interface-stateOf"></a>

**`stateOf`** · `packages/agent-factory/src/task/core-test-kit.ts:328` · constant · ×0 files · ×0 uses

```ts
export const stateOf
```

<a id="interface-taskEntry"></a>

**`taskEntry`** · `packages/agent-factory/src/task/core-test-kit.ts:442` · constant · ×0 files · ×0 uses

```ts
export const taskEntry
```

A wave task as a `tasks` event stores it: `spec` with its task id.

<a id="interface-taskId"></a>

**`taskId`** · `packages/agent-factory/src/task/core-test-kit.ts:437` · constant · ×0 files · ×0 uses

```ts
export const taskId
```

<a id="interface-taskOf"></a>

**`taskOf`** · `packages/agent-factory/src/task/core-test-kit.ts:462-466` · constant · ×0 files · ×0 uses

```ts
export const taskOf
```

<a id="interface-testPath"></a>

**`testPath`** · `packages/agent-factory/src/task/core-test-kit.ts:108` · constant · ×0 files · ×0 uses

```ts
export let testPath: string
```

A PATH without any directory that holds `agent-worktree`.

<a id="interface-useCoreFixture"></a>

**`useCoreFixture`** · `packages/agent-factory/src/task/core-test-kit.ts:137-163` · function · ×0 files · ×0 uses

```ts
export function useCoreFixture(): void
```

Sets up the test file's fixture and registers its hooks; call once at the top of the file.

<a id="interface-waveId"></a>

**`waveId`** · `packages/agent-factory/src/task/core-test-kit.ts:436` · constant · ×0 files · ×0 uses

```ts
export const waveId
```

The running test's wave id of series `series` (1-9), number `n`; its task ids `taskId(n)`.

<a id="interface-writeRestingTask"></a>

**`writeRestingTask`** · `packages/agent-factory/src/task/core-test-kit.ts:374-384` · function · ×0 files · ×0 uses

```ts
export async function writeRestingTask(repo: string, state: State = "blocked", fields: Partial<TaskRecord> = {}): Promise<TaskRecord>
```

Writes a task as an ended runner left it, no process started: its branch at `main`, its session in `state`
(`running`: its runner died). `fields` override `fakeRecord`'s. A real runner can take it up.
