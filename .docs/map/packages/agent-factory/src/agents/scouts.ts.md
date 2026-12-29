# `packages/agent-factory/src/agents/scouts.ts`

Starts, tracks, cancels and reads scouts, the read-only agents that explore a repository and update its map.

Tasks, waves, plans, workspaces and the supervisor's session send scouts to answer a question about code without filling their own context. This module keeps each scout's record and starts its background process; that process does the work and callers wait for or read the result here. A scout has a type, `scout` or `explainer` (which writes no map).

Consumes:
- The caller's identity, plan and working folder, which the caller has already resolved
- The entry of the scout's type: which parameters it takes and whether the supervisor may pick its tier
- The wave's or repository's model settings
- The agent contracts by name, from which a request's `answer` is chosen
- Agent launch records, to find the session a scout's cost comes from

Provides:
- A new scout, or the running one of the same map, type and answer contract with the same task
- A check of a call's `params` against its type: an unknown name or a wrong value is invalid, a null one is left out
- A scout's state, cost, report, typed answer and the map entries it wrote; all but the cost also without reading its session
- A done scout whose report cannot be read says why in its `error`, and still names the report file while there is one
- A scout's parameters read with defaults for `questions`, `writes` and `length`, shown beside its other fields
- Cancelling one scout or all of a caller's but those the caller keeps, and listing all scouts of a plan; one that cannot be cancelled does not keep the others from it and is logged and answered with its error
- A scout at a commit the request names, whatever the caller's folder holds
- The receiver check of `submit_report`, which refuses a blank report
- For a named contract, a version of `submit_report` that also requires an `answer` of its schema

Invariants:
- A final state is never overwritten, so a late `done` cannot undo a cancel
- A cancel records the state before it stops the process
- The process lock is taken before the record exists, so an unfinished scout without a live lock holder counts as interrupted
- The lock is read before the record, also when live scouts are counted; the other way round a scout that just finished looks interrupted
- Only a session caller may pick the tier, mini or small, and only for a type that allows it (the plain scout); every other scout runs on its role's tier
- Parameters are stored whole in the record's `params`; records without it hold them in `questions`, `writes` and `length`, and only the one reading function reads both forms
- A done scout with an answer contract has its `answer.json`: its view reads the file and fails without it
- The snapshots are taken from the repository's top level: from a subfolder they would miss files
- Without a commit named by the request, the declared commit holds what the caller's own check of the map reads, else an overview the scout writes is stale there at once: the full folder snapshot for a task, for every other caller the files of the index with their working tree edits, one deleted only on disk included

State:
- `<factory home>/scouts/<caller key>/<id>/`: the record `scout.jsonl`, the write log `written.jsonl`, the lock, the process log, the report and `answer.json`
- A git ref `refs/factory/scouts/<id>` that keeps the commit of the scout's folder alive while the scout runs: the named commit or the folder snapshot

Facts:
- A field's `initial` fills on write only: a scout stored without a role is read as scout by an explicit default, one without an answer contract as none
- An unknown `answer` name is refused before a scout is joined or stored
- An explainer's handle is `scout:<id>`, like every scout's
- Without a named commit the folder a scout reads is the full snapshot, so for a caller other than a task it can hold untracked files that the map at the declared commit lacks
- For a caller other than a task no ref holds a declared commit that was not named; it is meant for the scout's run only
- Joining a running scout ignores the new request's params and tier; map, type, answer contract and task are compared, over all callers and plans
- The record still names the type `role` and the task `concern`
- A scout's view parses its whole session file to sum its cost, so listings, polls and readers that hold the session's summary use the reads without cost
- Folders of ended scouts are never pruned: counting live scouts reads a record only where the lock is held
- Listing a plan's scouts still reads the record of every scout of every plan, since a scout's folder names its caller, not its plan
- Waiting for a scout gives up after 15 minutes and says so; the scout goes on
- A folder without a commit is refused unless the request names one: the snapshots are commits on HEAD
- The declaration keeps no wave: the runner reads it from the calling task

## Directory

- [`packages/agent-factory/src/agents/`](../agents.md)

## Imports

- [`packages/agent-factory/src/agents/agent-runs.ts`](agent-runs.ts.md)
- [`packages/agent-factory/src/agents/hand-over.ts`](hand-over.ts.md)
- [`packages/agent-factory/src/agents/metrics.ts`](metrics.ts.md)
- [`packages/agent-factory/src/agents/subagents.ts`](subagents.ts.md)
- [`packages/agent-factory/src/agents/thread-transcript.ts`](thread-transcript.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/agent-values.ts`](../base/agent-values.ts.md)
- [`packages/agent-factory/src/base/config.ts`](../base/config.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/home.ts`](../base/home.ts.md)
- [`packages/agent-factory/src/base/job.ts`](../base/job.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](../base/lock.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](../base/settings.ts.md)
- [`packages/agent-factory/src/base/spawn.ts`](../base/spawn.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-scouts.ts`](../actions/actions-scouts.ts.md)
- [`packages/agent-factory/src/actions/agent-tools.ts`](../actions/agent-tools.ts.md)
- [`packages/agent-factory/src/actions/hand-over-tool.ts`](../actions/hand-over-tool.ts.md)
- [`packages/agent-factory/src/actions/map-tools.ts`](../actions/map-tools.ts.md)
- [`packages/agent-factory/src/actions/spawn-subagent-tool.ts`](../actions/spawn-subagent-tool.ts.md)
- [`packages/agent-factory/src/agents/explainers.ts`](explainers.ts.md)
- [`packages/agent-factory/src/agents/scout-runner.ts`](scout-runner.ts.md)
- [`packages/agent-factory/src/agents/scout-test-kit.ts`](scout-test-kit.ts.md)
- [`packages/agent-factory/src/notify/notice-look.ts`](../notify/notice-look.ts.md)
- [`packages/agent-factory/src/plan/report-finding.ts`](../plan/report-finding.ts.md)
- [`packages/agent-factory/src/task/ops.ts`](../task/ops.ts.md)
- [`packages/agent-factory/src/task/prepare-branch.ts`](../task/prepare-branch.ts.md)
- [`packages/agent-factory/src/task/task-views.ts`](../task/task-views.ts.md)
- [`packages/agent-factory/src/views/cards.ts`](../views/cards.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](../wave/orchestrator.ts.md)
- [`packages/agent-factory/src/wave/role-figures.ts`](../wave/role-figures.ts.md)
- [`packages/agent-factory/src/wave/scout-caller.ts`](../wave/scout-caller.ts.md)
- [`packages/agent-factory/src/wave/wave-cancel.ts`](../wave/wave-cancel.ts.md)
- [`packages/agent-factory/src/wave/wave-kept.ts`](../wave/wave-kept.ts.md)
- [`packages/agent-factory/src/wave/wave-map-update.ts`](../wave/wave-map-update.ts.md)
- [`packages/agent-factory/src/wave/wave-table.ts`](../wave/wave-table.ts.md)
- [`packages/agent-factory/src/wave/wave-task-steps.ts`](../wave/wave-task-steps.ts.md)
- [`packages/agent-factory/src/wave/wave-test-kit.ts`](../wave/wave-test-kit.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ScoutView`](#interface-ScoutView) | interface | ×7 | ×20 | A scout as this package answers it: clients of `answers.ts` read all but `answer`. | `packages/agent-factory/src/agents/scouts.ts:128-131` |
| [`cancelScouts`](#interface-cancelScouts) | function | ×4 | ×5 | Cancels every scout of `caller` that has not ended (a cancelled task or wave), except those `isKept` holds for. One… | `packages/agent-factory/src/agents/scouts.ts:394-402` |
| [`readScout`](#interface-readScout) | function | ×4 | ×6 |  | `packages/agent-factory/src/agents/scouts.ts:281-285` |
| [`ScoutDeclaration`](#interface-ScoutDeclaration) | interface | ×3 | ×4 |  | `packages/agent-factory/src/agents/scouts.ts:99-122` |
| [`recordScoutState`](#interface-recordScoutState) | function | ×3 | ×8 | Sets the scout's state unless it is final already; a stale read is read again. | `packages/agent-factory/src/agents/scouts.ts:248-268` |
| [`sendScout`](#interface-sendScout) | function | ×3 | ×3 | The scout for `request`: the one of its type and its repository's map working on the task (joined), else a new one.… | `packages/agent-factory/src/agents/scouts.ts:552-575` |
| [`SCOUT_LIMIT`](#interface-SCOUT_LIMIT) | constant | ×2 | ×2 |  | `packages/agent-factory/src/agents/scouts.ts:53` |
| [`realPath`](#interface-realPath) | function | ×2 | ×2 | `path` with its symlinks resolved; as given (absolute) when it does not exist. | `packages/agent-factory/src/agents/scouts.ts:441-447` |
| [`scoutDir`](#interface-scoutDir) | function | ×2 | ×2 |  | `packages/agent-factory/src/agents/scouts.ts:137-139` |
| [`scoutDirs`](#interface-scoutDirs) | function | ×2 | ×2 |  | `packages/agent-factory/src/agents/scouts.ts:155-162` |
| [`scoutJob`](#interface-scoutJob) | constant | ×2 | ×3 | Scouts as detached jobs: the id is the scout's directory; the job ends with a final scout state. | `packages/agent-factory/src/agents/scouts.ts:288-296` |
| [`scoutView`](#interface-scoutView) | function | ×2 | ×3 | The scout's view; `usage.cost` in dollars, unrounded. | `packages/agent-factory/src/agents/scouts.ts:360-363` |
| [`scoutsDir`](#interface-scoutsDir) | function | ×2 | ×2 |  | `packages/agent-factory/src/agents/scouts.ts:133-135` |
| [`waitForScout`](#interface-waitForScout) | function | ×2 | ×4 | Waits until the scout in `dir` ended or was interrupted, 15 minutes at the latest. | `packages/agent-factory/src/agents/scouts.ts:481-489` |
| [`PlanScout`](#interface-PlanScout) | type | ×1 | ×1 | A scout started for a plan, whoever started it. | `packages/agent-factory/src/agents/scouts.ts:417` |
| [`SCOUT_RUNNER_PATH`](#interface-SCOUT_RUNNER_PATH) | constant | ×1 | ×1 | `import.meta.dirname`, not Bun's `import.meta.dir`: inside Pi the latter is not this directory. | `packages/agent-factory/src/agents/scouts.ts:77` |
| [`SCOUT_SNAPSHOT_REFS`](#interface-SCOUT_SNAPSHOT_REFS) | constant | ×1 | ×1 | Where the refs of the scouts' snapshots are: each is deleted when its scout ends. | `packages/agent-factory/src/agents/scouts.ts:80` |
| [`ScoutReport`](#interface-ScoutReport) | type | ×1 | ×1 | A scout's report, with the value of its named contract where its starter asked for one. | `packages/agent-factory/src/agents/scouts.ts:60` |
| [`cancelScout`](#interface-cancelScout) | function | ×1 | ×1 | Cancels the scout in `dir` unless it ended: state `cancelled`, then its runner (and the child) stopped. | `packages/agent-factory/src/agents/scouts.ts:383-388` |
| [`checkSubmitReport`](#interface-checkSubmitReport) | constant | ×1 | ×1 |  | `packages/agent-factory/src/agents/scouts.ts:55-57` |
| [`directoryPath`](#interface-directoryPath) | function | ×1 | ×3 | `path` as repo-map's DirectoryPath: no leading `./`, no trailing `/`; `.` is the root (""). | `packages/agent-factory/src/agents/scouts.ts:71-74` |
| [`isAtNamedCommit`](#interface-isAtNamedCommit) | function | ×1 | ×1 | Whether the scout's folder `root` holds the commit its request named rather than a snapshot of its caller's folder. | `packages/agent-factory/src/agents/scouts.ts:91-94` |
| [`liveScouts`](#interface-liveScouts) | function | ×1 | ×1 | The scouts (of `caller`, default all) with a live runner that have not ended; only a held lock's record is read. | `packages/agent-factory/src/agents/scouts.ts:366-374` |
| [`planScouts`](#interface-planScouts) | function | ×1 | ×1 | Every scout of `plan` (its store), oldest first. | `packages/agent-factory/src/agents/scouts.ts:420-435` |
| [`reportContract`](#interface-reportContract) | function | ×1 | ×1 | The `submit_report` a scout hands over with: the general one, or one that also takes an `answer` of the contract… | `packages/agent-factory/src/agents/scouts.ts:63-68` |
| [`runningScouts`](#interface-runningScouts) | function | ×1 | ×1 | How many of `caller`'s scouts run now: state `running` with a live runner. | `packages/agent-factory/src/agents/scouts.ts:377-380` |
| [`scoutAnswerPath`](#interface-scoutAnswerPath) | function | ×1 | ×1 | Where a done scout's runner leaves the `answer` it handed over. | `packages/agent-factory/src/agents/scouts.ts:147-149` |
| [`scoutDirOf`](#interface-scoutDirOf) | function | ×1 | ×1 | The folder of the scout whose id is `id` or starts with it. | `packages/agent-factory/src/agents/scouts.ts:578-580` |
| [`scoutFacts`](#interface-scoutFacts) | function | ×1 | ×1 | The scout's view without its usage: reads the scout's own files, never its session. A done scout whose report cannot be… | `packages/agent-factory/src/agents/scouts.ts:325-357` |
| [`scoutLockPath`](#interface-scoutLockPath) | function | ×1 | ×1 | The scout runner's pid lock. | `packages/agent-factory/src/agents/scouts.ts:142-144` |
| [`scoutSnapshotRef`](#interface-scoutSnapshotRef) | function | ×1 | ×2 | The ref that keeps the commit a scout's folder is made of alive while the scout runs. | `packages/agent-factory/src/agents/scouts.ts:83-85` |
| [`scoutTier`](#interface-scoutTier) | function | ×1 | ×1 | The tier `tier` a scout of `type` and a `caller` runs on; undefined: its role's. | `packages/agent-factory/src/agents/scouts.ts:465-471` |
| [`subagentParams`](#interface-subagentParams) | function | ×1 | ×1 | The given parameters of a `scouts.start` call, null ones left out: refused where `type` does not take one or its value… | `packages/agent-factory/src/agents/scouts.ts:450-461` |
| [`writeScoutDeclaration`](#interface-writeScoutDeclaration) | function | ×1 | ×1 | Stores the scout as queued in `dir`; refused where one is stored already. | `packages/agent-factory/src/agents/scouts.ts:212-220` |
| [`writtenLog`](#interface-writtenLog) | function | ×1 | ×2 | The log of the scout's map writes, one item per accepted overview or note and per confirmed note path. | `packages/agent-factory/src/agents/scouts.ts:304-306` |
| [`writtenPaths`](#interface-writtenPaths) | function | ×1 | ×1 | The directories and files the scout wrote, in add order, each once. | `packages/agent-factory/src/agents/scouts.ts:309-312` |
| [`NewScout`](#interface-NewScout) | type | ×0 | ×0 | A scout to be stored: a parameter not given is left out. | `packages/agent-factory/src/agents/scouts.ts:125` |
| [`ScoutFold`](#interface-ScoutFold) | interface | ×0 | ×0 |  | `packages/agent-factory/src/agents/scouts.ts:270-277` |
| [`ScoutParams`](#interface-ScoutParams) | type | ×0 | ×0 | A scout's parameters as read: those its type does not take have their default too. `writes`: the directories… | `packages/agent-factory/src/agents/scouts.ts:97` |
| [`ScoutRequest`](#interface-ScoutRequest) | type | ×0 | ×0 | `repo`: the primary checkout of `dir`. `waveOverrides`: the settings of the wave whose models it runs on, null: the… | `packages/agent-factory/src/agents/scouts.ts:509-521` |
| [`scoutLog`](#interface-scoutLog) | function | ×0 | ×0 |  | `packages/agent-factory/src/agents/scouts.ts:196-198` |
| [`startScout`](#interface-startScout) | function | ×0 | ×0 | Writes the scout's record (`queued`) under its lock and starts its runner; a runner that does not start records… | `packages/agent-factory/src/agents/scouts.ts:405-414` |

<a id="interface-ScoutView"></a>

**`ScoutView`** · `packages/agent-factory/src/agents/scouts.ts:128-131` · interface · ×7 files · ×20 uses

```ts
export interface ScoutView extends PublishedScoutView
```

A scout as this package answers it: clients of `answers.ts` read all but `answer`.

<a id="interface-cancelScouts"></a>

**`cancelScouts`** · `packages/agent-factory/src/agents/scouts.ts:394-402` · function · ×4 files · ×5 uses

```ts
export async function cancelScouts(caller: AgentCaller, isKept: (declaration: ScoutDeclaration) => boolean = () => false): Promise<string[]>
```

Cancels every scout of `caller` that has not ended (a cancelled task or wave), except those `isKept` holds for. One that
could not be cancelled keeps no other from it: it is logged and answered with its error, as it may still run and spend.

<a id="interface-readScout"></a>

**`readScout`** · `packages/agent-factory/src/agents/scouts.ts:281-285` · function · ×4 files · ×6 uses

```ts
export async function readScout(dir: string): Promise<Scout>
```

<a id="interface-ScoutDeclaration"></a>

**`ScoutDeclaration`** · `packages/agent-factory/src/agents/scouts.ts:99-122` · interface · ×3 files · ×4 uses

```ts
export interface ScoutDeclaration
```

<a id="interface-recordScoutState"></a>

**`recordScoutState`** · `packages/agent-factory/src/agents/scouts.ts:248-268` · function · ×3 files · ×8 uses

```ts
export async function recordScoutState(dir: string, state: ScoutState, error?: string): Promise<void>
```

Sets the scout's state unless it is final already; a stale read is read again.

<a id="interface-sendScout"></a>

**`sendScout`** · `packages/agent-factory/src/agents/scouts.ts:552-575` · function · ×3 files · ×3 uses

```ts
export async function sendScout(request: ScoutRequest, env?: RunnerEnv): Promise<{ dir: string; joined: boolean }>
```

The scout for `request`: the one of its type and its repository's map working on the task (joined), else a new one. `dir`: the scout's directory.

<a id="interface-SCOUT_LIMIT"></a>

**`SCOUT_LIMIT`** · `packages/agent-factory/src/agents/scouts.ts:53` · constant · ×2 files · ×2 uses

```ts
export const SCOUT_LIMIT
```

<a id="interface-realPath"></a>

**`realPath`** · `packages/agent-factory/src/agents/scouts.ts:441-447` · function · ×2 files · ×2 uses

```ts
export function realPath(path: string): string
```

`path` with its symlinks resolved; as given (absolute) when it does not exist.

<a id="interface-scoutDir"></a>

**`scoutDir`** · `packages/agent-factory/src/agents/scouts.ts:137-139` · function · ×2 files · ×2 uses

```ts
export function scoutDir(caller: AgentCaller, id: string): string
```

<a id="interface-scoutDirs"></a>

**`scoutDirs`** · `packages/agent-factory/src/agents/scouts.ts:155-162` · function · ×2 files · ×2 uses

```ts
export async function scoutDirs(caller?: AgentCaller): Promise<string[]>
```

<a id="interface-scoutJob"></a>

**`scoutJob`** · `packages/agent-factory/src/agents/scouts.ts:288-296` · constant · ×2 files · ×3 uses

```ts
export const scoutJob: JobKind<Scout>
```

Scouts as detached jobs: the id is the scout's directory; the job ends with a final scout state.

<a id="interface-scoutView"></a>

**`scoutView`** · `packages/agent-factory/src/agents/scouts.ts:360-363` · function · ×2 files · ×3 uses

```ts
export async function scoutView(dir: string): Promise<ScoutView>
```

The scout's view; `usage.cost` in dollars, unrounded.

<a id="interface-scoutsDir"></a>

**`scoutsDir`** · `packages/agent-factory/src/agents/scouts.ts:133-135` · function · ×2 files · ×2 uses

```ts
export function scoutsDir(): string
```

<a id="interface-waitForScout"></a>

**`waitForScout`** · `packages/agent-factory/src/agents/scouts.ts:481-489` · function · ×2 files · ×4 uses

```ts
export async function waitForScout(dir: string, signal?: AbortSignal): Promise<{ scout: ScoutView; timedOut: boolean }>
```

Waits until the scout in `dir` ended or was interrupted, 15 minutes at the latest.

<a id="interface-PlanScout"></a>

**`PlanScout`** · `packages/agent-factory/src/agents/scouts.ts:417` · type · ×1 files · ×1 uses

```ts
export type PlanScout
```

A scout started for a plan, whoever started it.

<a id="interface-SCOUT_RUNNER_PATH"></a>

**`SCOUT_RUNNER_PATH`** · `packages/agent-factory/src/agents/scouts.ts:77` · constant · ×1 files · ×1 uses

```ts
export const SCOUT_RUNNER_PATH
```

`import.meta.dirname`, not Bun's `import.meta.dir`: inside Pi the latter is not this directory.

<a id="interface-SCOUT_SNAPSHOT_REFS"></a>

**`SCOUT_SNAPSHOT_REFS`** · `packages/agent-factory/src/agents/scouts.ts:80` · constant · ×1 files · ×1 uses

```ts
export const SCOUT_SNAPSHOT_REFS
```

Where the refs of the scouts' snapshots are: each is deleted when its scout ends.

<a id="interface-ScoutReport"></a>

**`ScoutReport`** · `packages/agent-factory/src/agents/scouts.ts:60` · type · ×1 files · ×1 uses

```ts
export type ScoutReport
```

A scout's report, with the value of its named contract where its starter asked for one.

<a id="interface-cancelScout"></a>

**`cancelScout`** · `packages/agent-factory/src/agents/scouts.ts:383-388` · function · ×1 files · ×1 uses

```ts
export async function cancelScout(dir: string): Promise<void>
```

Cancels the scout in `dir` unless it ended: state `cancelled`, then its runner (and the child) stopped.

<a id="interface-checkSubmitReport"></a>

**`checkSubmitReport`** · `packages/agent-factory/src/agents/scouts.ts:55-57` · constant · ×1 files · ×1 uses

```ts
export const checkSubmitReport
```

<a id="interface-directoryPath"></a>

**`directoryPath`** · `packages/agent-factory/src/agents/scouts.ts:71-74` · function · ×1 files · ×3 uses

```ts
export function directoryPath(path: string): string
```

`path` as repo-map's DirectoryPath: no leading `./`, no trailing `/`; `.` is the root ("").

<a id="interface-isAtNamedCommit"></a>

**`isAtNamedCommit`** · `packages/agent-factory/src/agents/scouts.ts:91-94` · function · ×1 files · ×1 uses

```ts
export async function isAtNamedCommit(root: string, id: string): Promise<boolean>
```

Whether the scout's folder `root` holds the commit its request named rather than a snapshot of its caller's folder.

<a id="interface-liveScouts"></a>

**`liveScouts`** · `packages/agent-factory/src/agents/scouts.ts:366-374` · function · ×1 files · ×1 uses

```ts
export async function liveScouts(caller?: AgentCaller): Promise<{ dir: string; scout: Scout }[]>
```

The scouts (of `caller`, default all) with a live runner that have not ended; only a held lock's record is read.

<a id="interface-planScouts"></a>

**`planScouts`** · `packages/agent-factory/src/agents/scouts.ts:420-435` · function · ×1 files · ×1 uses

```ts
export async function planScouts(plan: string): Promise<PlanScout[]>
```

Every scout of `plan` (its store), oldest first.

<a id="interface-reportContract"></a>

**`reportContract`** · `packages/agent-factory/src/agents/scouts.ts:63-68` · function · ×1 files · ×1 uses

```ts
export function reportContract(answerContract: string | null): AgentContract<ScoutReport>
```

The `submit_report` a scout hands over with: the general one, or one that also takes an `answer` of the contract `answerContract`.

<a id="interface-runningScouts"></a>

**`runningScouts`** · `packages/agent-factory/src/agents/scouts.ts:377-380` · function · ×1 files · ×1 uses

```ts
export async function runningScouts(caller: AgentCaller): Promise<number>
```

How many of `caller`'s scouts run now: state `running` with a live runner.

<a id="interface-scoutAnswerPath"></a>

**`scoutAnswerPath`** · `packages/agent-factory/src/agents/scouts.ts:147-149` · function · ×1 files · ×1 uses

```ts
export function scoutAnswerPath(dir: string): string
```

Where a done scout's runner leaves the `answer` it handed over.

<a id="interface-scoutDirOf"></a>

**`scoutDirOf`** · `packages/agent-factory/src/agents/scouts.ts:578-580` · function · ×1 files · ×1 uses

```ts
export async function scoutDirOf(id: string): Promise<string>
```

The folder of the scout whose id is `id` or starts with it.

<a id="interface-scoutFacts"></a>

**`scoutFacts`** · `packages/agent-factory/src/agents/scouts.ts:325-357` · function · ×1 files · ×1 uses

```ts
export async function scoutFacts(dir: string): Promise<Omit<ScoutView, "usage">>
```

The scout's view without its usage: reads the scout's own files, never its session. A done scout whose report cannot be
read says why in `error`, and still names the file while there is one.

<a id="interface-scoutLockPath"></a>

**`scoutLockPath`** · `packages/agent-factory/src/agents/scouts.ts:142-144` · function · ×1 files · ×1 uses

```ts
export function scoutLockPath(dir: string): string
```

The scout runner's pid lock.

<a id="interface-scoutSnapshotRef"></a>

**`scoutSnapshotRef`** · `packages/agent-factory/src/agents/scouts.ts:83-85` · function · ×1 files · ×2 uses

```ts
export function scoutSnapshotRef(id: string): string
```

The ref that keeps the commit a scout's folder is made of alive while the scout runs.

<a id="interface-scoutTier"></a>

**`scoutTier`** · `packages/agent-factory/src/agents/scouts.ts:465-471` · function · ×1 files · ×1 uses

```ts
export function scoutTier(caller: AgentCaller["kind"], tier: unknown, type: SubagentType): Tier | undefined
```

The tier `tier` a scout of `type` and a `caller` runs on; undefined: its role's.

<a id="interface-subagentParams"></a>

**`subagentParams`** · `packages/agent-factory/src/agents/scouts.ts:450-461` · function · ×1 files · ×1 uses

```ts
export function subagentParams(type: SubagentType, given: Readonly<Record<string, unknown>> = {}): SubagentParams
```

The given parameters of a `scouts.start` call, null ones left out: refused where `type` does not take one or its value is wrong.

<a id="interface-writeScoutDeclaration"></a>

**`writeScoutDeclaration`** · `packages/agent-factory/src/agents/scouts.ts:212-220` · function · ×1 files · ×1 uses

```ts
export async function writeScoutDeclaration(dir: string, declaration: NewScout): Promise<void>
```

Stores the scout as queued in `dir`; refused where one is stored already.

<a id="interface-writtenLog"></a>

**`writtenLog`** · `packages/agent-factory/src/agents/scouts.ts:304-306` · function · ×1 files · ×2 uses

```ts
export function writtenLog(dir: string): Log<typeof written.fields>
```

The log of the scout's map writes, one item per accepted overview or note and per confirmed note path.

<a id="interface-writtenPaths"></a>

**`writtenPaths`** · `packages/agent-factory/src/agents/scouts.ts:309-312` · function · ×1 files · ×1 uses

```ts
export async function writtenPaths(dir: string): Promise<string[]>
```

The directories and files the scout wrote, in add order, each once.

<a id="interface-NewScout"></a>

**`NewScout`** · `packages/agent-factory/src/agents/scouts.ts:125` · type · ×0 files · ×0 uses

```ts
export type NewScout
```

A scout to be stored: a parameter not given is left out.

<a id="interface-ScoutFold"></a>

**`ScoutFold`** · `packages/agent-factory/src/agents/scouts.ts:270-277` · interface · ×0 files · ×0 uses

```ts
export interface ScoutFold
```

<a id="interface-ScoutParams"></a>

**`ScoutParams`** · `packages/agent-factory/src/agents/scouts.ts:97` · type · ×0 files · ×0 uses

```ts
export type ScoutParams
```

A scout's parameters as read: those its type does not take have their default too. `writes`: the directories (`directoryPath`) whose overview it may write; scouts stored before hold map paths.

<a id="interface-ScoutRequest"></a>

**`ScoutRequest`** · `packages/agent-factory/src/agents/scouts.ts:509-521` · type · ×0 files · ×0 uses

```ts
export type ScoutRequest
```

`repo`: the primary checkout of `dir`. `waveOverrides`: the settings of the wave whose models it runs on, null: the repository's.
`params`: those the agent and its record are given; `writes` as given. `tier`: the supervisor's pick (`scoutTier`); absent: the role's.
`commit`: a commit of `repo` the scout explores instead of the state of `dir`. `answer`: the name of a contract in
`AGENT_CONTRACTS` whose value the scout hands over beside its report.

<a id="interface-scoutLog"></a>

**`scoutLog`** · `packages/agent-factory/src/agents/scouts.ts:196-198` · function · ×0 files · ×0 uses

```ts
export function scoutLog(dir: string): Log<typeof scout.fields>
```

<a id="interface-startScout"></a>

**`startScout`** · `packages/agent-factory/src/agents/scouts.ts:405-414` · function · ×0 files · ×0 uses

```ts
export async function startScout(declaration: NewScout, env: RunnerEnv = process.env): Promise<string>
```

Writes the scout's record (`queued`) under its lock and starts its runner; a runner that does not start records `failed`. Resolves with its directory.
