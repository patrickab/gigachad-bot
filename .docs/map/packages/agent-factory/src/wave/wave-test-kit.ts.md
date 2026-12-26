# `packages/agent-factory/src/wave/wave-test-kit.ts`

Shared fixture for the wave tests: real git repositories, ready-made waves and task sessions.

It lets a test begin with a wave in a chosen state, for example all tasks done or awaiting review, without running any agent. The sessions are written by hand in Pi's on-disk format.

Consumes:
- The case numbering, git environment and copied repositories of base/base-test-kit.ts, and the task session entry of task/core-test-kit.ts
- Pi's session file format, copied by hand into the entries written here

Provides:
- A fresh case directory and environment per test, with every wave, task and slot process stopped after it
- A repository per test with the wave's and its tasks' branches, copied from one built once per process for each config and set of branches
- A recorded approving final review of the wave's branch as it is, so a test of what follows the review needs no reviewer
- A way to hold the runner's lock during a test, so a poke leaves its marker and starts no runner
- A count of how often each wave's log is read, so a test can show what an answer does not read

Invariants:
- The fixture must be set up once at the top of a test file, and tests use the test function it returns
- The ids of the ready-made wave, its tasks and their sessions carry a random part per run, so a concurrent run in another worktree never matches these runners; those of uuid and read carry none
- Wave runners are stopped before task runners: a living wave runner would start new tasks
- An orchestrator's, reviewer's or scout's session written by hand needs an agent record too, since readers find those sessions only through records; a task's is found through its task record

State:
- The current case directory and a counter of waves, as module variables; files in a temporary directory removed after the test file

Facts:
- The read count spies on memory-store's folded read, so it must be restored after use
- The recorded approval names the branch's commit at that moment: a commit added to the branch afterwards is not approved
- The extra commit a test puts on the wave's branch is made by `git fast-import` without a checkout: a worktree that has the branch checked out keeps its files and then shows a difference
- The first 8 characters of a wave's id name its home, so the ids read counts up differ there; the ready-made wave's are the same in every test, each of which has a factory home of its own
- The sessions' recorded folder does not exist on purpose, as an earlier run would have left it: the runner moves the session to its own folder

## Directory

- [`packages/agent-factory/src/wave/`](../wave.md)

## Imports

- [`packages/agent-factory/src/agents/agent-contexts.ts`](../agents/agent-contexts.ts.md)
- [`packages/agent-factory/src/agents/agent-roles.ts`](../agents/agent-roles.ts.md)
- [`packages/agent-factory/src/agents/agent-runs.ts`](../agents/agent-runs.ts.md)
- [`packages/agent-factory/src/agents/scouts.ts`](../agents/scouts.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/base-test-kit.ts`](../base/base-test-kit.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](../base/lock.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/core.ts`](../core.ts.md)
- [`packages/agent-factory/src/pool/pi-slots.ts`](../pool/pi-slots.ts.md)
- [`packages/agent-factory/src/task/core-test-kit.ts`](../task/core-test-kit.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](../task/tasks.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](orchestrator.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-review.ts`](wave-review.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](wave-store.ts.md)

## Imported by

- [`packages/agent-factory/src/central/central-test-kit.ts`](../central/central-test-kit.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`commit`](#interface-commit) | function | ×1 | ×2 |  | `packages/agent-factory/src/wave/wave-test-kit.ts:56-61` |
| [`declaration`](#interface-declaration) | function | ×1 | ×2 |  | `packages/agent-factory/src/wave/wave-test-kit.ts:211-227` |
| [`BRANCH`](#interface-BRANCH) | constant | ×0 | ×0 |  | `packages/agent-factory/src/wave/wave-test-kit.ts:67` |
| [`REVIEWER`](#interface-REVIEWER) | constant | ×0 | ×0 |  | `packages/agent-factory/src/wave/wave-test-kit.ts:168` |
| [`RUN`](#interface-RUN) | constant | ×0 | ×0 | Part of every fixed id and session id here: a concurrent test run (another worktree) never matches these runners. | `packages/agent-factory/src/wave/wave-test-kit.ts:64` |
| [`TAG`](#interface-TAG) | constant | ×0 | ×0 |  | `packages/agent-factory/src/wave/wave-test-kit.ts:66` |
| [`WAVE`](#interface-WAVE) | constant | ×0 | ×0 |  | `packages/agent-factory/src/wave/wave-test-kit.ts:65` |
| [`approveBranch`](#interface-approveBranch) | function | ×0 | ×0 | Records an approving final review of the wave's central branch as it is: a test of what comes after it needs no… | `packages/agent-factory/src/wave/wave-test-kit.ts:171-173` |
| [`branchFolder`](#interface-branchFolder) | function | ×0 | ×0 | A folder with the task's branch checked out, for a test that works on the branch by hand; remove it after. | `packages/agent-factory/src/wave/wave-test-kit.ts:145-149` |
| [`caseDir`](#interface-caseDir) | constant | ×0 | ×0 |  | `packages/agent-factory/src/wave/wave-test-kit.ts:35` |
| [`countWaveReads`](#interface-countWaveReads) | function | ×0 | ×0 | Counts the reads of a wave's log from now on, until `restore`. | `packages/agent-factory/src/wave/wave-test-kit.ts:296-299` |
| [`eachWave`](#interface-eachWave) | function | ×0 | ×0 | A wave whose tasks `keys` each rest in `state` on a task branch off the wave's central branch with `&lt;key>.txt`… | `packages/agent-factory/src/wave/wave-test-kit.ts:152-157` |
| [`endedScout`](#interface-endedScout) | function | ×0 | ×0 | A scout of `caller` that ran and ended done, its session holding `entries` and its launch recorded; answers its session… | `packages/agent-factory/src/wave/wave-test-kit.ts:283-293` |
| [`expectLandedAsOne`](#interface-expectLandedAsOne) | function | ×0 | ×0 | Asserts the wave `WAVE()` landed on `main` as one commit on `below` (main's log under it, newest first): the wave's… | `packages/agent-factory/src/wave/wave-test-kit.ts:137-142` |
| [`folded`](#interface-folded) | function | ×0 | ×0 |  | `packages/agent-factory/src/wave/wave-test-kit.ts:241-245` |
| [`getWave`](#interface-getWave) | constant | ×0 | ×0 |  | `packages/agent-factory/src/wave/wave-test-kit.ts:190` |
| [`holding`](#interface-holding) | function | ×0 | ×0 | Holds the runner's lock in this process while `act` runs: a poke leaves its marker and starts no runner. | `packages/agent-factory/src/wave/wave-test-kit.ts:198-205` |
| [`read`](#interface-read) | function | ×0 | ×0 | The fold `readWave` answers for a new wave with `events` (its own home: the id's first 8 characters name it). | `packages/agent-factory/src/wave/wave-test-kit.ts:234-239` |
| [`seedAgentRecord`](#interface-seedAgentRecord) | function | ×0 | ×0 | Records a launch of the agent `handle` in `session` as its launch does, for a session a test writes by hand: readers… | `packages/agent-factory/src/wave/wave-test-kit.ts:250-252` |
| [`seedOrchestratorRecord`](#interface-seedOrchestratorRecord) | function | ×0 | ×0 | `seedAgentRecord` of the orchestrator of the wave `id`, its session in its home. | `packages/agent-factory/src/wave/wave-test-kit.ts:255-258` |
| [`sessionCall`](#interface-sessionCall) | function | ×0 | ×0 | A model call of `cost` dollars as Pi writes it: an assistant message, or a `usage` entry of kind `cache_warm`. | `packages/agent-factory/src/wave/wave-test-kit.ts:268-272` |
| [`sessionPath`](#interface-sessionPath) | constant | ×0 | ×0 | The session file of the wave's task `key`. | `packages/agent-factory/src/wave/wave-test-kit.ts:176` |
| [`setState`](#interface-setState) | function | ×0 | ×0 | Appends a state to the session of the wave's task `key` (made with its header and task entry when missing). | `packages/agent-factory/src/wave/wave-test-kit.ts:179-188` |
| [`spec`](#interface-spec) | constant | ×0 | ×0 |  | `packages/agent-factory/src/wave/wave-test-kit.ts:229` |
| [`stage`](#interface-stage) | constant | ×0 | ×0 |  | `packages/agent-factory/src/wave/wave-test-kit.ts:247` |
| [`states`](#interface-states) | constant | ×0 | ×0 |  | `packages/agent-factory/src/wave/wave-test-kit.ts:230` |
| [`taskId`](#interface-taskId) | constant | ×0 | ×0 |  | `packages/agent-factory/src/wave/wave-test-kit.ts:68` |
| [`taskRecord`](#interface-taskRecord) | function | ×0 | ×0 | The record of the wave's task `key`, the `n`th: its branch `task-&lt;key>` (not made). | `packages/agent-factory/src/wave/wave-test-kit.ts:71-74` |
| [`timeline`](#interface-timeline) | constant | ×0 | ×0 |  | `packages/agent-factory/src/wave/wave-test-kit.ts:192` |
| [`useWaveFixture`](#interface-useWaveFixture) | function | ×0 | ×0 | Sets up the test file's fixture and registers its hooks; answers the file's `test`. | `packages/agent-factory/src/wave/wave-test-kit.ts:39-54` |
| [`uuid`](#interface-uuid) | function | ×0 | ×0 |  | `packages/agent-factory/src/wave/wave-test-kit.ts:207-209` |
| [`waveCommit`](#interface-waveCommit) | function | ×0 | ×0 | A commit on the wave's central branch, checked out nowhere: `fast-import` makes it in one process, without a worktree. | `packages/agent-factory/src/wave/wave-test-kit.ts:160-166` |
| [`waveHeldSlots`](#interface-waveHeldSlots) | constant | ×0 | ×0 | The dirs of the pi-slots a live process holds for the wave. | `packages/agent-factory/src/wave/wave-test-kit.ts:194-195` |
| [`waveRepo`](#interface-waveRepo) | function | ×0 | ×0 | A wave whose tasks' runs are over: the wave's central branch holds one commit per task (a adds b.txt, then b after a… | `packages/agent-factory/src/wave/wave-test-kit.ts:119-131` |
| [`waves`](#interface-waves) | constant | ×0 | ×0 |  | `packages/agent-factory/src/wave/wave-test-kit.ts:232` |
| [`writeJsonl`](#interface-writeJsonl) | function | ×0 | ×0 | Writes `entries` as a JSONL session file at `path`, its directory made; answers `path`. | `packages/agent-factory/src/wave/wave-test-kit.ts:261-265` |
| [`writeScoutSession`](#interface-writeScoutSession) | function | ×0 | ×0 | The session file of the scout of `caller` in `dir`, one model call of `usage`, and its launch's agent record. | `packages/agent-factory/src/wave/wave-test-kit.ts:275-280` |

<a id="interface-commit"></a>

**`commit`** · `packages/agent-factory/src/wave/wave-test-kit.ts:56-61` · function · ×1 files · ×2 uses

```ts
export function commit(cwd: string, file: string, text: string, message: string): string
```

<a id="interface-declaration"></a>

**`declaration`** · `packages/agent-factory/src/wave/wave-test-kit.ts:211-227` · function · ×1 files · ×2 uses

```ts
export function declaration(id: string, overrides: Partial<WaveDeclaration> = {}): WaveDeclaration
```

<a id="interface-BRANCH"></a>

**`BRANCH`** · `packages/agent-factory/src/wave/wave-test-kit.ts:67` · constant · ×0 files · ×0 uses

```ts
export const BRANCH
```

<a id="interface-REVIEWER"></a>

**`REVIEWER`** · `packages/agent-factory/src/wave/wave-test-kit.ts:168` · constant · ×0 files · ×0 uses

```ts
export const REVIEWER
```

<a id="interface-RUN"></a>

**`RUN`** · `packages/agent-factory/src/wave/wave-test-kit.ts:64` · constant · ×0 files · ×0 uses

```ts
export const RUN
```

Part of every fixed id and session id here: a concurrent test run (another worktree) never matches these runners.

<a id="interface-TAG"></a>

**`TAG`** · `packages/agent-factory/src/wave/wave-test-kit.ts:66` · constant · ×0 files · ×0 uses

```ts
export const TAG
```

<a id="interface-WAVE"></a>

**`WAVE`** · `packages/agent-factory/src/wave/wave-test-kit.ts:65` · constant · ×0 files · ×0 uses

```ts
export const WAVE
```

<a id="interface-approveBranch"></a>

**`approveBranch`** · `packages/agent-factory/src/wave/wave-test-kit.ts:171-173` · function · ×0 files · ×0 uses

```ts
export async function approveBranch(repo: string): Promise<void>
```

Records an approving final review of the wave's central branch as it is: a test of what comes after it needs no reviewer.

<a id="interface-branchFolder"></a>

**`branchFolder`** · `packages/agent-factory/src/wave/wave-test-kit.ts:145-149` · function · ×0 files · ×0 uses

```ts
export function branchFolder(record: TaskRecord): string
```

A folder with the task's branch checked out, for a test that works on the branch by hand; remove it after.

<a id="interface-caseDir"></a>

**`caseDir`** · `packages/agent-factory/src/wave/wave-test-kit.ts:35` · constant · ×0 files · ×0 uses

```ts
export let caseDir: string
```

<a id="interface-countWaveReads"></a>

**`countWaveReads`** · `packages/agent-factory/src/wave/wave-test-kit.ts:296-299` · function · ×0 files · ×0 uses

```ts
export function countWaveReads()
```

Counts the reads of a wave's log from now on, until `restore`.

<a id="interface-eachWave"></a>

**`eachWave`** · `packages/agent-factory/src/wave/wave-test-kit.ts:152-157` · function · ×0 files · ×0 uses

```ts
export async function eachWave(keys: string[], state = "reviewing", plan: string | null = null): Promise<string>
```

A wave whose tasks `keys` each rest in `state` on a task branch off the wave's central branch with `<key>.txt` committed, as commit-on-rest leaves it.

<a id="interface-endedScout"></a>

**`endedScout`** · `packages/agent-factory/src/wave/wave-test-kit.ts:283-293` · function · ×0 files · ×0 uses

```ts
export async function endedScout(caller: AgentCaller, repo: string, plan: string | null, createdAt: string, entries: readonly object[]): Promise<string>
```

A scout of `caller` that ran and ended done, its session holding `entries` and its launch recorded; answers its session file.

<a id="interface-expectLandedAsOne"></a>

**`expectLandedAsOne`** · `packages/agent-factory/src/wave/wave-test-kit.ts:137-142` · function · ×0 files · ×0 uses

```ts
export function expectLandedAsOne(repo: string, below: string, subjects = ["feat: add b", "feat: add c"]): void
```

Asserts the wave `WAVE()` landed on `main` as one commit on `below` (main's log under it, newest first): the
wave's title, the tree of its ref, `subjects` (oldest first) its task commits under the ref.

<a id="interface-folded"></a>

**`folded`** · `packages/agent-factory/src/wave/wave-test-kit.ts:241-245` · function · ×0 files · ×0 uses

```ts
export function folded(tasks: ReturnType<typeof spec>[], started: string[] = []): Promise<WaveFold>
```

<a id="interface-getWave"></a>

**`getWave`** · `packages/agent-factory/src/wave/wave-test-kit.ts:190` · constant · ×0 files · ×0 uses

```ts
export const getWave
```

<a id="interface-holding"></a>

**`holding`** · `packages/agent-factory/src/wave/wave-test-kit.ts:198-205` · function · ×0 files · ×0 uses

```ts
export async function holding<T>(act: () => Promise<T>): Promise<T>
```

Holds the runner's lock in this process while `act` runs: a poke leaves its marker and starts no runner.

<a id="interface-read"></a>

**`read`** · `packages/agent-factory/src/wave/wave-test-kit.ts:234-239` · function · ×0 files · ×0 uses

```ts
export async function read(events: WaveEvent[], overrides: Partial<WaveDeclaration> = {}): Promise<WaveFold>
```

The fold `readWave` answers for a new wave with `events` (its own home: the id's first 8 characters name it).

<a id="interface-seedAgentRecord"></a>

**`seedAgentRecord`** · `packages/agent-factory/src/wave/wave-test-kit.ts:250-252` · function · ×0 files · ×0 uses

```ts
export async function seedAgentRecord(handle: string, role: AgentRole, caller: AgentCaller, session: AgentSession): Promise<void>
```

Records a launch of the agent `handle` in `session` as its launch does, for a session a test writes by hand: readers find sessions only through records.

<a id="interface-seedOrchestratorRecord"></a>

**`seedOrchestratorRecord`** · `packages/agent-factory/src/wave/wave-test-kit.ts:255-258` · function · ×0 files · ×0 uses

```ts
export async function seedOrchestratorRecord(id: string): Promise<void>
```

`seedAgentRecord` of the orchestrator of the wave `id`, its session in its home.

<a id="interface-sessionCall"></a>

**`sessionCall`** · `packages/agent-factory/src/wave/wave-test-kit.ts:268-272` · function · ×0 files · ×0 uses

```ts
export function sessionCall(timestamp: string, cost: number, kind: "message" | "cache_warm" = "message"): object
```

A model call of `cost` dollars as Pi writes it: an assistant message, or a `usage` entry of kind `cache_warm`.

<a id="interface-sessionPath"></a>

**`sessionPath`** · `packages/agent-factory/src/wave/wave-test-kit.ts:176` · constant · ×0 files · ×0 uses

```ts
export const sessionPath
```

The session file of the wave's task `key`.

<a id="interface-setState"></a>

**`setState`** · `packages/agent-factory/src/wave/wave-test-kit.ts:179-188` · function · ×0 files · ×0 uses

```ts
export function setState(key: string, state: string, round = 1): void
```

Appends a state to the session of the wave's task `key` (made with its header and task entry when missing).

<a id="interface-spec"></a>

**`spec`** · `packages/agent-factory/src/wave/wave-test-kit.ts:229` · constant · ×0 files · ×0 uses

```ts
export const spec
```

<a id="interface-stage"></a>

**`stage`** · `packages/agent-factory/src/wave/wave-test-kit.ts:247` · constant · ×0 files · ×0 uses

```ts
export const stage
```

<a id="interface-states"></a>

**`states`** · `packages/agent-factory/src/wave/wave-test-kit.ts:230` · constant · ×0 files · ×0 uses

```ts
export const states
```

<a id="interface-taskId"></a>

**`taskId`** · `packages/agent-factory/src/wave/wave-test-kit.ts:68` · constant · ×0 files · ×0 uses

```ts
export const taskId
```

<a id="interface-taskRecord"></a>

**`taskRecord`** · `packages/agent-factory/src/wave/wave-test-kit.ts:71-74` · function · ×0 files · ×0 uses

```ts
export function taskRecord(repo: string, key: string, n: number): TaskRecord
```

The record of the wave's task `key`, the `n`th: its branch `task-<key>` (not made).

<a id="interface-timeline"></a>

**`timeline`** · `packages/agent-factory/src/wave/wave-test-kit.ts:192` · constant · ×0 files · ×0 uses

```ts
export const timeline
```

<a id="interface-useWaveFixture"></a>

**`useWaveFixture`** · `packages/agent-factory/src/wave/wave-test-kit.ts:39-54` · function · ×0 files · ×0 uses

```ts
export function useWaveFixture(): ReturnType<typeof caseTests>
```

Sets up the test file's fixture and registers its hooks; answers the file's `test`.

<a id="interface-uuid"></a>

**`uuid`** · `packages/agent-factory/src/wave/wave-test-kit.ts:207-209` · function · ×0 files · ×0 uses

```ts
export function uuid(n: number): string
```

<a id="interface-waveCommit"></a>

**`waveCommit`** · `packages/agent-factory/src/wave/wave-test-kit.ts:160-166` · function · ×0 files · ×0 uses

```ts
export function waveCommit(repo: string, file: string, text: string, message: string): void
```

A commit on the wave's central branch, checked out nowhere: `fast-import` makes it in one process, without a worktree.

<a id="interface-waveHeldSlots"></a>

**`waveHeldSlots`** · `packages/agent-factory/src/wave/wave-test-kit.ts:194-195` · constant · ×0 files · ×0 uses

```ts
export const waveHeldSlots
```

The dirs of the pi-slots a live process holds for the wave.

<a id="interface-waveRepo"></a>

**`waveRepo`** · `packages/agent-factory/src/wave/wave-test-kit.ts:119-131` · function · ×0 files · ×0 uses

```ts
export async function waveRepo(config = 'gates:\n  - ["true"]\n', state = "done", overrides: Overrides = {}, plan: string | null = null, goal?: string): Promise<string>
```

A wave whose tasks' runs are over: the wave's central branch holds one commit per task (a adds b.txt, then b after a adds
c.txt), the tasks' sessions rest in `state`; with `goal` it is orchestrated. Returns the repo.

<a id="interface-waves"></a>

**`waves`** · `packages/agent-factory/src/wave/wave-test-kit.ts:232` · constant · ×0 files · ×0 uses

```ts
export let waves
```

<a id="interface-writeJsonl"></a>

**`writeJsonl`** · `packages/agent-factory/src/wave/wave-test-kit.ts:261-265` · function · ×0 files · ×0 uses

```ts
export function writeJsonl(path: string, entries: readonly object[]): string
```

Writes `entries` as a JSONL session file at `path`, its directory made; answers `path`.

<a id="interface-writeScoutSession"></a>

**`writeScoutSession`** · `packages/agent-factory/src/wave/wave-test-kit.ts:275-280` · function · ×0 files · ×0 uses

```ts
export async function writeScoutSession(dir: string, caller: AgentCaller, usage: Usage): Promise<void>
```

The session file of the scout of `caller` in `dir`, one model call of `usage`, and its launch's agent record.
