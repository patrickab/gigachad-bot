# `packages/agent-factory/src/wave/wave-test-kit.ts`

Shared fixture for the wave tests: real git repositories, ready-made waves and task sessions.

It lets a test begin with a wave in a chosen state, for example all tasks done or awaiting review, without running any agent. The sessions are written by hand in Pi's on-disk format.

Consumes:
- The case numbering, git environment, factory git and copied repositories of base/base-test-kit.ts
- The task entry, session writer and stand-in task runner of task/core-test-kit.ts
- Pi's session file format, copied by hand into the entries written here

Provides:
- A fresh case directory and environment per test, with every wave and task runner stopped after it
- A repository per test with the wave's and its tasks' branches, copied from one built once per process for each config and set of branches
- A recorded approving final review of the wave's branch as it is, so a test of what follows the review needs no reviewer
- A way to hold the runner's lock during a test, so a poke leaves its marker and starts no runner
- Live stand-in runners for a wave's started tasks or for a wave itself, and a building wave that stands still
- A wait that pokes the ready-made wave's runner twice, so that a whole first look lies behind the test
- A started task of a wave, or an orchestrator's session, written together with the records readers find it by
- Goals and waves serving them, written by hand, for waves linked across plans
- A count of how often each wave's log is read, so a test can show what an answer does not read
- A check that a wave without a plan landed as one commit on `main`, whose second parent only the factory's git shows as the wave's ref
- A way to leave a landed wave as a runner does that died right after the target moved: no merge event and no record of landed commits
- A hook that changes the brainstorm right before a caller gets the plan-records lock
- A way to make a wave's log unreadable, as an event of a newer release would

Invariants:
- The fixture must be set up once at the top of a test file, and tests use the test function it returns
- The ids of the ready-made wave, its tasks and their sessions carry a random part per run, so a concurrent run in another worktree never matches these runners; those of uuid and read carry none
- Wave runners are stopped before task runners: a living wave runner would start new tasks
- An orchestrator's, reviewer's or scout's session written by hand needs an agent record too, since readers find those sessions only through records; a task's is found through its task record

State:
- The current case directory and a counter of waves, as module variables; files in a temporary directory removed after the test file

Facts:
- A started task at work reads interrupted without a live runner, so its wave stands still: a test of a wave at work keeps runners for them
- The read count spies on memory-store's folded read, so it must be restored after use
- The recorded approval names the branch's commit at that moment: a commit added to the branch afterwards is not approved
- The extra commit a test puts on the wave's branch is made by `git fast-import` without a checkout: a worktree that has the branch checked out keeps its files and then shows a difference
- The first 8 characters of a wave's id name its home, so the ids read counts up differ there; the ready-made wave's are the same in every test, each of which has a factory home of its own
- The sessions' recorded folder does not exist on purpose, as an earlier run would have left it: the runner moves the session to its own folder
- A test that makes a wave unreadable must remove it before it ends, or a cleanup that lists every wave throws

## Directory

- [`packages/agent-factory/src/wave/`](../wave.md)

## Imports

- [`packages/agent-factory/src/agents/agent-contexts.ts`](../agents/agent-contexts.ts.md)
- [`packages/agent-factory/src/agents/agent-roles.ts`](../agents/agent-roles.ts.md)
- [`packages/agent-factory/src/agents/agent-runs.ts`](../agents/agent-runs.ts.md)
- [`packages/agent-factory/src/agents/scouts.ts`](../agents/scouts.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/base-test-kit.ts`](../base/base-test-kit.ts.md)
- [`packages/agent-factory/src/base/home.ts`](../base/home.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](../base/lock.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/core.ts`](../core.ts.md)
- [`packages/agent-factory/src/plan/brainstorm.ts`](../plan/brainstorm.ts.md)
- [`packages/agent-factory/src/pool/pi-slots.ts`](../pool/pi-slots.ts.md)
- [`packages/agent-factory/src/task/core-test-kit.ts`](../task/core-test-kit.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](../task/tasks.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](orchestrator.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-review.ts`](wave-review.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](wave-store.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-test-kit.ts`](../actions/actions-test-kit.ts.md)
- [`packages/agent-factory/src/central-worktree/central-test-kit.ts`](../central-worktree/central-test-kit.ts.md)
- [`packages/agent-factory/src/plan/plan-test-kit.ts`](../plan/plan-test-kit.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`commit`](#interface-commit) | function | ×2 | ×5 |  | `packages/agent-factory/src/wave/wave-test-kit.ts:65-70` |
| [`declaration`](#interface-declaration) | function | ×2 | ×3 |  | `packages/agent-factory/src/wave/wave-test-kit.ts:293-309` |
| [`caseDir`](#interface-caseDir) | constant | ×1 | ×3 |  | `packages/agent-factory/src/wave/wave-test-kit.ts:44` |
| [`BRANCH`](#interface-BRANCH) | constant | ×0 | ×0 |  | `packages/agent-factory/src/wave/wave-test-kit.ts:76` |
| [`REVIEWER`](#interface-REVIEWER) | constant | ×0 | ×0 |  | `packages/agent-factory/src/wave/wave-test-kit.ts:191` |
| [`RUN`](#interface-RUN) | constant | ×0 | ×0 | Part of every fixed id and session id here: a concurrent test run (another worktree) never matches these runners. | `packages/agent-factory/src/wave/wave-test-kit.ts:73` |
| [`TAG`](#interface-TAG) | constant | ×0 | ×0 |  | `packages/agent-factory/src/wave/wave-test-kit.ts:75` |
| [`WAVE`](#interface-WAVE) | constant | ×0 | ×0 |  | `packages/agent-factory/src/wave/wave-test-kit.ts:74` |
| [`addGoal`](#interface-addGoal) | function | ×0 | ×0 | A goal of the plan `planName` in the brainstorm of `brainstormRepo` that links to the goals `after`; `repo` builds it,… | `packages/agent-factory/src/wave/wave-test-kit.ts:239-242` |
| [`approveBranch`](#interface-approveBranch) | function | ×0 | ×0 | Records an approving final review of the wave's central branch as it is: a test of what comes after it needs no… | `packages/agent-factory/src/wave/wave-test-kit.ts:194-196` |
| [`beforePlanRecordsLock`](#interface-beforePlanRecordsLock) | function | ×0 | ×0 | Runs `change` each time a caller asks for the plan-records lock, before it gets it, until `restore`. | `packages/agent-factory/src/wave/wave-test-kit.ts:251-258` |
| [`branchFolder`](#interface-branchFolder) | function | ×0 | ×0 | A folder with the task's branch checked out, for a test that works on the branch by hand; remove it after. | `packages/agent-factory/src/wave/wave-test-kit.ts:164-168` |
| [`countWaveReads`](#interface-countWaveReads) | function | ×0 | ×0 | Counts the reads of a wave's log from now on, until `restore`. | `packages/agent-factory/src/wave/wave-test-kit.ts:414-417` |
| [`eachWave`](#interface-eachWave) | function | ×0 | ×0 | A wave whose tasks `keys` each rest in `state` on a task branch off the wave's central branch with `&lt;key>.txt`… | `packages/agent-factory/src/wave/wave-test-kit.ts:171-176` |
| [`editGoal`](#interface-editGoal) | function | ×0 | ×0 | Writes the plan name or the links of the goal `goalId`, as the user does. | `packages/agent-factory/src/wave/wave-test-kit.ts:245-248` |
| [`endedScout`](#interface-endedScout) | function | ×0 | ×0 | A scout of `caller` that ran and ended done, its session holding `entries` and its launch recorded; answers its session… | `packages/agent-factory/src/wave/wave-test-kit.ts:401-411` |
| [`expectLandedAsOne`](#interface-expectLandedAsOne) | function | ×0 | ×0 | Asserts the wave `WAVE()`, of no plan, landed on `main` as one commit on `below` (main's log under it, newest first):… | `packages/agent-factory/src/wave/wave-test-kit.ts:146-152` |
| [`folded`](#interface-folded) | function | ×0 | ×0 |  | `packages/agent-factory/src/wave/wave-test-kit.ts:323-327` |
| [`forgetLanding`](#interface-forgetLanding) | function | ×0 | ×0 | Cuts the log of the wave `WAVE()` back to before its `merge` event and drops the record of landed commits: as if its… | `packages/agent-factory/src/wave/wave-test-kit.ts:155-161` |
| [`getWave`](#interface-getWave) | constant | ×0 | ×0 |  | `packages/agent-factory/src/wave/wave-test-kit.ts:221` |
| [`goalWave`](#interface-goalWave) | function | ×0 | ×0 | A wave `&lt;planName>/&lt;name>` of the plan store `&lt;repo>/&lt;planName>`, serving `goals`; its branch off `target` holds one… | `packages/agent-factory/src/wave/wave-test-kit.ts:261-269` |
| [`holding`](#interface-holding) | function | ×0 | ×0 | Holds the runner's lock in this process while `act` runs: a poke leaves its marker and starts no runner. | `packages/agent-factory/src/wave/wave-test-kit.ts:229-236` |
| [`keepTaskRunners`](#interface-keepTaskRunners) | function | ×0 | ×0 | Until the test's end a runner lives for each started task: without one a task at work reads interrupted, and the wave… | `packages/agent-factory/src/wave/wave-test-kit.ts:214-219` |
| [`liveWaveRunner`](#interface-liveWaveRunner) | function | ×0 | ×0 | Stands in for the live runner of the wave `id`, holding its lock; answers the function that ends it. | `packages/agent-factory/src/wave/wave-test-kit.ts:359-368` |
| [`lookTwice`](#interface-lookTwice) | function | ×0 | ×0 | Pokes the wave `WAVE()` twice, each time until its runner took the poke: the second look follows a whole first one. | `packages/agent-factory/src/wave/wave-test-kit.ts:371-376` |
| [`makeUnreadable`](#interface-makeUnreadable) | function | ×0 | ×0 | Appends an event of a newer release to the wave's log, which this one cannot read. | `packages/agent-factory/src/wave/wave-test-kit.ts:288-291` |
| [`read`](#interface-read) | function | ×0 | ×0 | The fold `readWave` answers for a new wave with `events` (its own home: the id's first 8 characters name it). | `packages/agent-factory/src/wave/wave-test-kit.ts:316-321` |
| [`seedAgentRecord`](#interface-seedAgentRecord) | function | ×0 | ×0 | Records a launch of the agent `handle` in `session` as its launch does, for a session a test writes by hand: readers… | `packages/agent-factory/src/wave/wave-test-kit.ts:332-334` |
| [`seedOrchestratorRecord`](#interface-seedOrchestratorRecord) | function | ×0 | ×0 | `seedAgentRecord` of the orchestrator of the wave `id`, its session in its home. | `packages/agent-factory/src/wave/wave-test-kit.ts:337-340` |
| [`sessionCall`](#interface-sessionCall) | function | ×0 | ×0 | A model call of `cost` dollars as Pi writes it: an assistant message, or a `usage` entry of kind `cache_warm`. | `packages/agent-factory/src/wave/wave-test-kit.ts:386-390` |
| [`sessionPath`](#interface-sessionPath) | constant | ×0 | ×0 | The session file of the wave's task `key`. | `packages/agent-factory/src/wave/wave-test-kit.ts:199` |
| [`setBuilt`](#interface-setBuilt) | function | ×0 | ×0 | The wave is built and rests without a runner, as a rejected one does. | `packages/agent-factory/src/wave/wave-test-kit.ts:279-281` |
| [`setState`](#interface-setState) | function | ×0 | ×0 | Appends a state to the session of the wave's task `key` (made with its header and task entry when missing). | `packages/agent-factory/src/wave/wave-test-kit.ts:202-211` |
| [`spec`](#interface-spec) | constant | ×0 | ×0 |  | `packages/agent-factory/src/wave/wave-test-kit.ts:311` |
| [`stage`](#interface-stage) | constant | ×0 | ×0 |  | `packages/agent-factory/src/wave/wave-test-kit.ts:329` |
| [`standStill`](#interface-standStill) | function | ×0 | ×0 | Gives the building wave a started task `a` whose record is gone and a task `b` after it: `b` can never start, the wave… | `packages/agent-factory/src/wave/wave-test-kit.ts:272-276` |
| [`states`](#interface-states) | constant | ×0 | ×0 |  | `packages/agent-factory/src/wave/wave-test-kit.ts:312` |
| [`taskId`](#interface-taskId) | constant | ×0 | ×0 |  | `packages/agent-factory/src/wave/wave-test-kit.ts:77` |
| [`taskRecord`](#interface-taskRecord) | function | ×0 | ×0 | The record of the wave's task `key`, the `n`th: its branch `task-&lt;key>` (not made). | `packages/agent-factory/src/wave/wave-test-kit.ts:80-83` |
| [`timeline`](#interface-timeline) | constant | ×0 | ×0 |  | `packages/agent-factory/src/wave/wave-test-kit.ts:223` |
| [`useWaveFixture`](#interface-useWaveFixture) | function | ×0 | ×0 | Sets up the test file's fixture and registers its hooks; answers the file's `test`. | `packages/agent-factory/src/wave/wave-test-kit.ts:48-63` |
| [`uuid`](#interface-uuid) | function | ×0 | ×0 |  | `packages/agent-factory/src/wave/wave-test-kit.ts:283-285` |
| [`waveCommit`](#interface-waveCommit) | function | ×0 | ×0 | A commit on the wave's central branch, checked out nowhere: `fast-import` makes it in one process, without a worktree. | `packages/agent-factory/src/wave/wave-test-kit.ts:179-181` |
| [`waveHeldSlots`](#interface-waveHeldSlots) | constant | ×0 | ×0 | The dirs of the pi-slots a live process holds for the wave. | `packages/agent-factory/src/wave/wave-test-kit.ts:225-226` |
| [`waveRepo`](#interface-waveRepo) | function | ×0 | ×0 | A wave whose tasks' runs are over: the wave's central branch holds one commit per task (a adds b.txt, then b after a… | `packages/agent-factory/src/wave/wave-test-kit.ts:128-140` |
| [`waves`](#interface-waves) | constant | ×0 | ×0 |  | `packages/agent-factory/src/wave/wave-test-kit.ts:314` |
| [`writeJsonl`](#interface-writeJsonl) | function | ×0 | ×0 | Writes `entries` as a JSONL session file at `path`, its directory made; answers `path`. | `packages/agent-factory/src/wave/wave-test-kit.ts:379-383` |
| [`writeOrchestratorSession`](#interface-writeOrchestratorSession) | function | ×0 | ×0 | Writes `entries` as the session of the orchestrator of the wave `id` and records its launch; answers the session file. | `packages/agent-factory/src/wave/wave-test-kit.ts:343-348` |
| [`writeScoutSession`](#interface-writeScoutSession) | function | ×0 | ×0 | The session file of the scout of `caller` in `dir`, one model call of `usage`, and its launch's agent record. | `packages/agent-factory/src/wave/wave-test-kit.ts:393-398` |
| [`writeStartedTask`](#interface-writeStartedTask) | function | ×0 | ×0 | Stores the record of a task of a wave, writes its session with `entries` and adds it to the wave's log as `key`. | `packages/agent-factory/src/wave/wave-test-kit.ts:351-356` |

<a id="interface-commit"></a>

**`commit`** · `packages/agent-factory/src/wave/wave-test-kit.ts:65-70` · function · ×2 files · ×5 uses

```ts
export function commit(cwd: string, file: string, text: string, message: string): string
```

<a id="interface-declaration"></a>

**`declaration`** · `packages/agent-factory/src/wave/wave-test-kit.ts:293-309` · function · ×2 files · ×3 uses

```ts
export function declaration(id: string, overrides: Partial<WaveDeclaration> = {}): WaveDeclaration
```

<a id="interface-caseDir"></a>

**`caseDir`** · `packages/agent-factory/src/wave/wave-test-kit.ts:44` · constant · ×1 files · ×3 uses

```ts
export let caseDir: string
```

<a id="interface-BRANCH"></a>

**`BRANCH`** · `packages/agent-factory/src/wave/wave-test-kit.ts:76` · constant · ×0 files · ×0 uses

```ts
export const BRANCH
```

<a id="interface-REVIEWER"></a>

**`REVIEWER`** · `packages/agent-factory/src/wave/wave-test-kit.ts:191` · constant · ×0 files · ×0 uses

```ts
export const REVIEWER
```

<a id="interface-RUN"></a>

**`RUN`** · `packages/agent-factory/src/wave/wave-test-kit.ts:73` · constant · ×0 files · ×0 uses

```ts
export const RUN
```

Part of every fixed id and session id here: a concurrent test run (another worktree) never matches these runners.

<a id="interface-TAG"></a>

**`TAG`** · `packages/agent-factory/src/wave/wave-test-kit.ts:75` · constant · ×0 files · ×0 uses

```ts
export const TAG
```

<a id="interface-WAVE"></a>

**`WAVE`** · `packages/agent-factory/src/wave/wave-test-kit.ts:74` · constant · ×0 files · ×0 uses

```ts
export const WAVE
```

<a id="interface-addGoal"></a>

**`addGoal`** · `packages/agent-factory/src/wave/wave-test-kit.ts:239-242` · function · ×0 files · ×0 uses

```ts
export async function addGoal(brainstormRepo: string, planName: string, after: string[] = [], repo = ""): Promise<string>
```

A goal of the plan `planName` in the brainstorm of `brainstormRepo` that links to the goals `after`; `repo` builds it, by default that repository.

<a id="interface-approveBranch"></a>

**`approveBranch`** · `packages/agent-factory/src/wave/wave-test-kit.ts:194-196` · function · ×0 files · ×0 uses

```ts
export async function approveBranch(repo: string): Promise<void>
```

Records an approving final review of the wave's central branch as it is: a test of what comes after it needs no reviewer.

<a id="interface-beforePlanRecordsLock"></a>

**`beforePlanRecordsLock`** · `packages/agent-factory/src/wave/wave-test-kit.ts:251-258` · function · ×0 files · ×0 uses

```ts
export function beforePlanRecordsLock(change: () => Promise<void>): { restore: () => void }
```

Runs `change` each time a caller asks for the plan-records lock, before it gets it, until `restore`.

<a id="interface-branchFolder"></a>

**`branchFolder`** · `packages/agent-factory/src/wave/wave-test-kit.ts:164-168` · function · ×0 files · ×0 uses

```ts
export function branchFolder(record: TaskRecord): string
```

A folder with the task's branch checked out, for a test that works on the branch by hand; remove it after.

<a id="interface-countWaveReads"></a>

**`countWaveReads`** · `packages/agent-factory/src/wave/wave-test-kit.ts:414-417` · function · ×0 files · ×0 uses

```ts
export function countWaveReads()
```

Counts the reads of a wave's log from now on, until `restore`.

<a id="interface-eachWave"></a>

**`eachWave`** · `packages/agent-factory/src/wave/wave-test-kit.ts:171-176` · function · ×0 files · ×0 uses

```ts
export async function eachWave(keys: string[], state = "reviewing", plan: string | null = null, goal?: string): Promise<string>
```

A wave whose tasks `keys` each rest in `state` on a task branch off the wave's central branch with `<key>.txt` committed, as commit-on-rest leaves it.

<a id="interface-editGoal"></a>

**`editGoal`** · `packages/agent-factory/src/wave/wave-test-kit.ts:245-248` · function · ×0 files · ×0 uses

```ts
export async function editGoal(brainstormRepo: string, goalId: string, changes: { plan_name?: string; after?: string[] }): Promise<void>
```

Writes the plan name or the links of the goal `goalId`, as the user does.

<a id="interface-endedScout"></a>

**`endedScout`** · `packages/agent-factory/src/wave/wave-test-kit.ts:401-411` · function · ×0 files · ×0 uses

```ts
export async function endedScout(caller: AgentCaller, repo: string, plan: string | null, createdAt: string, entries: readonly object[]): Promise<string>
```

A scout of `caller` that ran and ended done, its session holding `entries` and its launch recorded; answers its session file.

<a id="interface-expectLandedAsOne"></a>

**`expectLandedAsOne`** · `packages/agent-factory/src/wave/wave-test-kit.ts:146-152` · function · ×0 files · ×0 uses

```ts
export function expectLandedAsOne(repo: string, below: string, subjects = ["feat: add b", "feat: add c"]): void
```

Asserts the wave `WAVE()`, of no plan, landed on `main` as one commit on `below` (main's log under it, newest
first): the wave's title, the tree of its ref, whose commit only the factory's git shows as merged, `subjects` (oldest first) its task commits under the ref.

<a id="interface-folded"></a>

**`folded`** · `packages/agent-factory/src/wave/wave-test-kit.ts:323-327` · function · ×0 files · ×0 uses

```ts
export function folded(tasks: ReturnType<typeof spec>[], started: string[] = []): Promise<WaveFold>
```

<a id="interface-forgetLanding"></a>

**`forgetLanding`** · `packages/agent-factory/src/wave/wave-test-kit.ts:155-161` · function · ×0 files · ×0 uses

```ts
export function forgetLanding(): void
```

Cuts the log of the wave `WAVE()` back to before its `merge` event and drops the record of landed commits: as if its runner died after the target moved.

<a id="interface-getWave"></a>

**`getWave`** · `packages/agent-factory/src/wave/wave-test-kit.ts:221` · constant · ×0 files · ×0 uses

```ts
export const getWave
```

<a id="interface-goalWave"></a>

**`goalWave`** · `packages/agent-factory/src/wave/wave-test-kit.ts:261-269` · function · ×0 files · ×0 uses

```ts
export async function goalWave(repo: string, planName: string, name: string, goals: string[], { target = planName, isQueued }: { target?: string; isQueued?: true } = {}): Promise<string>
```

A wave `<planName>/<name>` of the plan store `<repo>/<planName>`, serving `goals`; its branch off `target` holds one commit, of `<planName>-<name>.txt`.

<a id="interface-holding"></a>

**`holding`** · `packages/agent-factory/src/wave/wave-test-kit.ts:229-236` · function · ×0 files · ×0 uses

```ts
export async function holding<T>(act: () => Promise<T>): Promise<T>
```

Holds the runner's lock in this process while `act` runs: a poke leaves its marker and starts no runner.

<a id="interface-keepTaskRunners"></a>

**`keepTaskRunners`** · `packages/agent-factory/src/wave/wave-test-kit.ts:214-219` · function · ×0 files · ×0 uses

```ts
export async function keepTaskRunners(): Promise<void>
```

Until the test's end a runner lives for each started task: without one a task at work reads interrupted, and the wave stands still.

<a id="interface-liveWaveRunner"></a>

**`liveWaveRunner`** · `packages/agent-factory/src/wave/wave-test-kit.ts:359-368` · function · ×0 files · ×0 uses

```ts
export async function liveWaveRunner(id: string): Promise<() => Promise<void>>
```

Stands in for the live runner of the wave `id`, holding its lock; answers the function that ends it.

<a id="interface-lookTwice"></a>

**`lookTwice`** · `packages/agent-factory/src/wave/wave-test-kit.ts:371-376` · function · ×0 files · ×0 uses

```ts
export async function lookTwice(): Promise<void>
```

Pokes the wave `WAVE()` twice, each time until its runner took the poke: the second look follows a whole first one.

<a id="interface-makeUnreadable"></a>

**`makeUnreadable`** · `packages/agent-factory/src/wave/wave-test-kit.ts:288-291` · function · ×0 files · ×0 uses

```ts
export function makeUnreadable(waveId: string): void
```

Appends an event of a newer release to the wave's log, which this one cannot read.

<a id="interface-read"></a>

**`read`** · `packages/agent-factory/src/wave/wave-test-kit.ts:316-321` · function · ×0 files · ×0 uses

```ts
export async function read(events: WaveEvent[], overrides: Partial<WaveDeclaration> = {}): Promise<WaveFold>
```

The fold `readWave` answers for a new wave with `events` (its own home: the id's first 8 characters name it).

<a id="interface-seedAgentRecord"></a>

**`seedAgentRecord`** · `packages/agent-factory/src/wave/wave-test-kit.ts:332-334` · function · ×0 files · ×0 uses

```ts
export async function seedAgentRecord(handle: string, role: AgentRole, caller: AgentCaller, session: AgentSession): Promise<void>
```

Records a launch of the agent `handle` in `session` as its launch does, for a session a test writes by hand: readers find sessions only through records.

<a id="interface-seedOrchestratorRecord"></a>

**`seedOrchestratorRecord`** · `packages/agent-factory/src/wave/wave-test-kit.ts:337-340` · function · ×0 files · ×0 uses

```ts
export async function seedOrchestratorRecord(id: string): Promise<void>
```

`seedAgentRecord` of the orchestrator of the wave `id`, its session in its home.

<a id="interface-sessionCall"></a>

**`sessionCall`** · `packages/agent-factory/src/wave/wave-test-kit.ts:386-390` · function · ×0 files · ×0 uses

```ts
export function sessionCall(timestamp: string, cost: number, kind: "message" | "cache_warm" = "message"): object
```

A model call of `cost` dollars as Pi writes it: an assistant message, or a `usage` entry of kind `cache_warm`.

<a id="interface-sessionPath"></a>

**`sessionPath`** · `packages/agent-factory/src/wave/wave-test-kit.ts:199` · constant · ×0 files · ×0 uses

```ts
export const sessionPath
```

The session file of the wave's task `key`.

<a id="interface-setBuilt"></a>

**`setBuilt`** · `packages/agent-factory/src/wave/wave-test-kit.ts:279-281` · function · ×0 files · ×0 uses

```ts
export async function setBuilt(id: string): Promise<void>
```

The wave is built and rests without a runner, as a rejected one does.

<a id="interface-setState"></a>

**`setState`** · `packages/agent-factory/src/wave/wave-test-kit.ts:202-211` · function · ×0 files · ×0 uses

```ts
export function setState(key: string, state: string, round = 1): void
```

Appends a state to the session of the wave's task `key` (made with its header and task entry when missing).

<a id="interface-spec"></a>

**`spec`** · `packages/agent-factory/src/wave/wave-test-kit.ts:311` · constant · ×0 files · ×0 uses

```ts
export const spec
```

<a id="interface-stage"></a>

**`stage`** · `packages/agent-factory/src/wave/wave-test-kit.ts:329` · constant · ×0 files · ×0 uses

```ts
export const stage
```

<a id="interface-standStill"></a>

**`standStill`** · `packages/agent-factory/src/wave/wave-test-kit.ts:272-276` · function · ×0 files · ×0 uses

```ts
export async function standStill(id: string): Promise<void>
```

Gives the building wave a started task `a` whose record is gone and a task `b` after it: `b` can never start, the wave stands still.

<a id="interface-states"></a>

**`states`** · `packages/agent-factory/src/wave/wave-test-kit.ts:312` · constant · ×0 files · ×0 uses

```ts
export const states
```

<a id="interface-taskId"></a>

**`taskId`** · `packages/agent-factory/src/wave/wave-test-kit.ts:77` · constant · ×0 files · ×0 uses

```ts
export const taskId
```

<a id="interface-taskRecord"></a>

**`taskRecord`** · `packages/agent-factory/src/wave/wave-test-kit.ts:80-83` · function · ×0 files · ×0 uses

```ts
export function taskRecord(repo: string, key: string, n: number): TaskRecord
```

The record of the wave's task `key`, the `n`th: its branch `task-<key>` (not made).

<a id="interface-timeline"></a>

**`timeline`** · `packages/agent-factory/src/wave/wave-test-kit.ts:223` · constant · ×0 files · ×0 uses

```ts
export const timeline
```

<a id="interface-useWaveFixture"></a>

**`useWaveFixture`** · `packages/agent-factory/src/wave/wave-test-kit.ts:48-63` · function · ×0 files · ×0 uses

```ts
export function useWaveFixture(): ReturnType<typeof caseTests>
```

Sets up the test file's fixture and registers its hooks; answers the file's `test`.

<a id="interface-uuid"></a>

**`uuid`** · `packages/agent-factory/src/wave/wave-test-kit.ts:283-285` · function · ×0 files · ×0 uses

```ts
export function uuid(n: number): string
```

<a id="interface-waveCommit"></a>

**`waveCommit`** · `packages/agent-factory/src/wave/wave-test-kit.ts:179-181` · function · ×0 files · ×0 uses

```ts
export function waveCommit(repo: string, file: string, text: string, message: string): void
```

A commit on the wave's central branch, checked out nowhere: `fast-import` makes it in one process, without a worktree.

<a id="interface-waveHeldSlots"></a>

**`waveHeldSlots`** · `packages/agent-factory/src/wave/wave-test-kit.ts:225-226` · constant · ×0 files · ×0 uses

```ts
export const waveHeldSlots
```

The dirs of the pi-slots a live process holds for the wave.

<a id="interface-waveRepo"></a>

**`waveRepo`** · `packages/agent-factory/src/wave/wave-test-kit.ts:128-140` · function · ×0 files · ×0 uses

```ts
export async function waveRepo(config = 'gates:\n  - ["true"]\n', state = "done", overrides: Overrides = {}, plan: string | null = null, goal?: string): Promise<string>
```

A wave whose tasks' runs are over: the wave's central branch holds one commit per task (a adds b.txt, then b after a adds
c.txt), the tasks' sessions rest in `state`; with `goal` it is orchestrated. Returns the repo.

<a id="interface-waves"></a>

**`waves`** · `packages/agent-factory/src/wave/wave-test-kit.ts:314` · constant · ×0 files · ×0 uses

```ts
export let waves
```

<a id="interface-writeJsonl"></a>

**`writeJsonl`** · `packages/agent-factory/src/wave/wave-test-kit.ts:379-383` · function · ×0 files · ×0 uses

```ts
export function writeJsonl(path: string, entries: readonly object[]): string
```

Writes `entries` as a JSONL session file at `path`, its directory made; answers `path`.

<a id="interface-writeOrchestratorSession"></a>

**`writeOrchestratorSession`** · `packages/agent-factory/src/wave/wave-test-kit.ts:343-348` · function · ×0 files · ×0 uses

```ts
export async function writeOrchestratorSession(id: string, entries: readonly object[]): Promise<string>
```

Writes `entries` as the session of the orchestrator of the wave `id` and records its launch; answers the session file.

<a id="interface-writeScoutSession"></a>

**`writeScoutSession`** · `packages/agent-factory/src/wave/wave-test-kit.ts:393-398` · function · ×0 files · ×0 uses

```ts
export async function writeScoutSession(dir: string, caller: AgentCaller, usage: Usage): Promise<void>
```

The session file of the scout of `caller` in `dir`, one model call of `usage`, and its launch's agent record.

<a id="interface-writeStartedTask"></a>

**`writeStartedTask`** · `packages/agent-factory/src/wave/wave-test-kit.ts:351-356` · function · ×0 files · ×0 uses

```ts
export async function writeStartedTask(record: TaskRecord, key: string, entries: object[]): Promise<void>
```

Stores the record of a task of a wave, writes its session with `entries` and adds it to the wave's log as `key`.
