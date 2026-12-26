# `packages/agent-factory/src/agents/scouts.ts`

Starts, tracks, cancels and reads scouts, the read-only agents that explore a repository and update its map.

Tasks, waves, plans, workspaces and the supervisor's session send scouts to answer a question about code without filling their own context. This module keeps each scout's record and starts its background process; that process does the work and callers wait for or read the result here.

Consumes:
- The caller's identity, plan and working folder, which the caller has already resolved
- The wave's or repository's model settings
- Agent launch records, to find the session a scout's cost comes from

Provides:
- A new scout, or the running one of the same map with the same concern
- A scout's state, cost, report and the map entries it wrote; all but the cost also without reading its session
- Cancelling one scout or all of a caller's, and listing all scouts of a plan

Invariants:
- A final state is never overwritten, so a late `done` cannot undo a cancel
- A cancel records the state before it stops the process
- The process lock is taken before the record exists, so an unfinished scout without a live lock holder counts as interrupted
- The lock is read before the record, also when live scouts are counted; the other way round a scout that just finished looks interrupted
- Only a session caller may pick the tier, mini or small; every other scout runs on the scout role's tier
- The snapshots are taken from the repository's top level: from a subfolder they would miss files
- The declared commit holds what the caller's own check of the map reads, else an overview the scout writes is stale there at once: the full folder snapshot for a task, for every other caller the files of the index with their working tree edits, one deleted only on disk included

State:
- `<factory home>/scouts/<caller key>/<id>/`: the record `scout.jsonl`, the write log `written.jsonl`, the lock, the process log and the report
- A git ref `refs/factory/scouts/<id>` that keeps the folder snapshot alive while the scout runs

Facts:
- The folder a scout reads is always the full snapshot, so for a caller other than a task it can hold untracked files that the map at the declared commit lacks
- For a caller other than a task no ref holds the declared commit; it is meant for the scout's run only
- Joining a running scout ignores the new request's questions, writable directories, length and tier; only map and concern are compared, over all callers and plans
- A scout's view parses its whole session file to sum its cost, so listings, polls and readers that hold the session's summary use the reads without cost
- Folders of ended scouts are never pruned: counting live scouts reads a record only where the lock is held
- Listing a plan's scouts still reads the record of every scout of every plan, since a scout's folder names its caller, not its plan
- The written list holds files as well as directories, although its field comment names only directories
- Waiting for a scout gives up after 15 minutes and says so; the scout goes on
- A folder without a commit is refused: the snapshots are commits on HEAD
- The declaration keeps no wave: the runner reads it from the calling task

## Directory

- [`packages/agent-factory/src/agents/`](../agents.md)

## Imports

- [`packages/agent-factory/src/agents/agent-roles.ts`](agent-roles.ts.md)
- [`packages/agent-factory/src/agents/agent-runs.ts`](agent-runs.ts.md)
- [`packages/agent-factory/src/agents/metrics.ts`](metrics.ts.md)
- [`packages/agent-factory/src/agents/thread-transcript.ts`](thread-transcript.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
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
- [`packages/agent-factory/src/actions/agent-values.ts`](../actions/agent-values.ts.md)
- [`packages/agent-factory/src/actions/map-tools.ts`](../actions/map-tools.ts.md)
- [`packages/agent-factory/src/actions/scout-tool.ts`](../actions/scout-tool.ts.md)
- [`packages/agent-factory/src/agents/prompts.ts`](prompts.ts.md)
- [`packages/agent-factory/src/agents/scout-runner.ts`](scout-runner.ts.md)
- [`packages/agent-factory/src/agents/scout-test-kit.ts`](scout-test-kit.ts.md)
- [`packages/agent-factory/src/cli.ts`](../cli.ts.md)
- [`packages/agent-factory/src/notify/notice-look.ts`](../notify/notice-look.ts.md)
- [`packages/agent-factory/src/task/prepare-branch.ts`](../task/prepare-branch.ts.md)
- [`packages/agent-factory/src/task/task-views.ts`](../task/task-views.ts.md)
- [`packages/agent-factory/src/views/cards.ts`](../views/cards.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](../wave/orchestrator.ts.md)
- [`packages/agent-factory/src/wave/role-figures.ts`](../wave/role-figures.ts.md)
- [`packages/agent-factory/src/wave/scout-caller.ts`](../wave/scout-caller.ts.md)
- [`packages/agent-factory/src/wave/wave-cancel.ts`](../wave/wave-cancel.ts.md)
- [`packages/agent-factory/src/wave/wave-kept.ts`](../wave/wave-kept.ts.md)
- [`packages/agent-factory/src/wave/wave-table.ts`](../wave/wave-table.ts.md)
- [`packages/agent-factory/src/wave/wave-task-steps.ts`](../wave/wave-task-steps.ts.md)
- [`packages/agent-factory/src/wave/wave-test-kit.ts`](../wave/wave-test-kit.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ScoutView`](#interface-ScoutView) | interface | ×7 | ×21 | A scout as clients see it. `running`: its runner lives. `interrupted`: not final, its runner gone. | `packages/agent-factory/src/agents/scouts.ts:99-114` |
| [`SCOUT_ID_ENV`](#interface-SCOUT_ID_ENV) | constant | ×4 | ×7 | Set on a scout's runner and child: a scout starts no scout. | `packages/agent-factory/src/agents/scouts.ts:52` |
| [`SCOUT_COMMIT_ENV`](#interface-SCOUT_COMMIT_ENV) | constant | ×3 | ×3 |  | `packages/agent-factory/src/agents/scouts.ts:56` |
| [`SCOUT_DIR_ENV`](#interface-SCOUT_DIR_ENV) | constant | ×3 | ×3 | The scout child's environment: its directory, its map's store and the commit it stamps facts with. | `packages/agent-factory/src/agents/scouts.ts:54` |
| [`SCOUT_MAP_STORE_ENV`](#interface-SCOUT_MAP_STORE_ENV) | constant | ×3 | ×4 |  | `packages/agent-factory/src/agents/scouts.ts:55` |
| [`cancelScouts`](#interface-cancelScouts) | function | ×3 | ×4 | Cancels every scout of `caller` that has not ended (a cancelled task or wave). | `packages/agent-factory/src/agents/scouts.ts:340-342` |
| [`readScout`](#interface-readScout) | function | ×3 | ×5 |  | `packages/agent-factory/src/agents/scouts.ts:246-250` |
| [`recordScoutState`](#interface-recordScoutState) | function | ×3 | ×8 | Sets the scout's state unless it is final already; a stale read is read again. | `packages/agent-factory/src/agents/scouts.ts:213-233` |
| [`SCOUT_PLAN_ENV`](#interface-SCOUT_PLAN_ENV) | constant | ×2 | ×2 | The store of the plan the scout was sent for; unset without a plan. | `packages/agent-factory/src/agents/scouts.ts:58` |
| [`realPath`](#interface-realPath) | function | ×2 | ×2 | `path` with its symlinks resolved; as given (absolute) when it does not exist. | `packages/agent-factory/src/agents/scouts.ts:381-387` |
| [`scoutDirs`](#interface-scoutDirs) | function | ×2 | ×2 |  | `packages/agent-factory/src/agents/scouts.ts:133-140` |
| [`scoutJob`](#interface-scoutJob) | constant | ×2 | ×3 | Scouts as detached jobs: the id is the scout's directory; the job ends with a final scout state. | `packages/agent-factory/src/agents/scouts.ts:253-261` |
| [`scoutView`](#interface-scoutView) | function | ×2 | ×3 | The scout's view; `usage.cost` in dollars, unrounded. | `packages/agent-factory/src/agents/scouts.ts:309-312` |
| [`scoutsDir`](#interface-scoutsDir) | function | ×2 | ×2 |  | `packages/agent-factory/src/agents/scouts.ts:116-118` |
| [`writtenLog`](#interface-writtenLog) | function | ×2 | ×3 | The log of the scout's map writes, one item per accepted overview or note and per confirmed note path. | `packages/agent-factory/src/agents/scouts.ts:269-271` |
| [`PlanScout`](#interface-PlanScout) | type | ×1 | ×1 | A scout started for a plan, whoever started it. | `packages/agent-factory/src/agents/scouts.ts:357` |
| [`SCOUT_LENGTHS`](#interface-SCOUT_LENGTHS) | constant | ×1 | ×1 | How long a scout's report may be; each has its budget text (`SCOUT_REPORT_BUDGETS`). | `packages/agent-factory/src/agents/scouts.ts:70` |
| [`SCOUT_LIMIT`](#interface-SCOUT_LIMIT) | constant | ×1 | ×1 |  | `packages/agent-factory/src/agents/scouts.ts:41` |
| [`SCOUT_RUNNER_PATH`](#interface-SCOUT_RUNNER_PATH) | constant | ×1 | ×1 | `import.meta.dirname`, not Bun's `import.meta.dir`: inside Pi the latter is not this directory. | `packages/agent-factory/src/agents/scouts.ts:50` |
| [`SCOUT_SNAPSHOT_REFS`](#interface-SCOUT_SNAPSHOT_REFS) | constant | ×1 | ×1 | Where the refs of the scouts' snapshots are: each is deleted when its scout ends. | `packages/agent-factory/src/agents/scouts.ts:61` |
| [`SUPERVISOR_SCOUT_TIERS`](#interface-SUPERVISOR_SCOUT_TIERS) | constant | ×1 | ×1 | The tiers the supervisor may pick for its scouts. | `packages/agent-factory/src/agents/scouts.ts:390` |
| [`ScoutDeclaration`](#interface-ScoutDeclaration) | interface | ×1 | ×2 |  | `packages/agent-factory/src/agents/scouts.ts:73-96` |
| [`ScoutLength`](#interface-ScoutLength) | type | ×1 | ×1 |  | `packages/agent-factory/src/agents/scouts.ts:71` |
| [`directoryPath`](#interface-directoryPath) | function | ×1 | ×2 | `path` as repo-map's DirectoryPath: no leading `./`, no trailing `/`; `.` is the root (""). | `packages/agent-factory/src/agents/scouts.ts:44-47` |
| [`planScouts`](#interface-planScouts) | function | ×1 | ×1 | Every scout of `plan` (its store), oldest first. | `packages/agent-factory/src/agents/scouts.ts:360-374` |
| [`runningScouts`](#interface-runningScouts) | function | ×1 | ×1 | How many of `caller`'s scouts run now: state `running` with a live runner. | `packages/agent-factory/src/agents/scouts.ts:326-329` |
| [`scoutDir`](#interface-scoutDir) | function | ×1 | ×1 |  | `packages/agent-factory/src/agents/scouts.ts:120-122` |
| [`scoutDirOf`](#interface-scoutDirOf) | function | ×1 | ×1 | The folder of the scout whose id is `id` or starts with it. | `packages/agent-factory/src/agents/scouts.ts:485-487` |
| [`scoutFacts`](#interface-scoutFacts) | function | ×1 | ×1 | The scout's view without its usage: reads the scout's own files, never its session. | `packages/agent-factory/src/agents/scouts.ts:287-306` |
| [`scoutSnapshotRef`](#interface-scoutSnapshotRef) | function | ×1 | ×2 | The ref that keeps a scout's snapshot of its caller's folder alive while the scout runs. | `packages/agent-factory/src/agents/scouts.ts:64-66` |
| [`scoutTier`](#interface-scoutTier) | function | ×1 | ×1 | The tier `tier` a scout of a `caller` runs on; undefined: the `scout` role's. | `packages/agent-factory/src/agents/scouts.ts:394-399` |
| [`sendScout`](#interface-sendScout) | function | ×1 | ×1 | The scout for `request`: the one of its repository's map working on the concern (joined), else a new one. `dir`: the… | `packages/agent-factory/src/agents/scouts.ts:457-482` |
| [`waitForScout`](#interface-waitForScout) | function | ×1 | ×2 | Waits until the scout in `dir` ended or was interrupted, 15 minutes at the latest. | `packages/agent-factory/src/agents/scouts.ts:409-417` |
| [`writeScoutDeclaration`](#interface-writeScoutDeclaration) | function | ×1 | ×1 |  | `packages/agent-factory/src/agents/scouts.ts:185-192` |
| [`ScoutFold`](#interface-ScoutFold) | interface | ×0 | ×0 |  | `packages/agent-factory/src/agents/scouts.ts:235-242` |
| [`ScoutRequest`](#interface-ScoutRequest) | type | ×0 | ×0 | `repo`: the primary checkout of `dir`. `waveOverrides`: the settings of the wave whose models it runs on, null: the… | `packages/agent-factory/src/agents/scouts.ts:433-444` |
| [`cancelScout`](#interface-cancelScout) | function | ×0 | ×0 | Cancels the scout in `dir` unless it ended: state `cancelled`, then its runner (and the child) stopped. | `packages/agent-factory/src/agents/scouts.ts:332-337` |
| [`scoutLockPath`](#interface-scoutLockPath) | function | ×0 | ×0 | The scout runner's pid lock. | `packages/agent-factory/src/agents/scouts.ts:125-127` |
| [`scoutLog`](#interface-scoutLog) | function | ×0 | ×0 |  | `packages/agent-factory/src/agents/scouts.ts:170-172` |
| [`startScout`](#interface-startScout) | function | ×0 | ×0 | Writes the scout's record (`queued`) under its lock and starts its runner; a runner that does not start records… | `packages/agent-factory/src/agents/scouts.ts:345-354` |

<a id="interface-ScoutView"></a>

**`ScoutView`** · `packages/agent-factory/src/agents/scouts.ts:99-114` · interface · ×7 files · ×21 uses

```ts
export interface ScoutView extends Omit<ScoutDeclaration, "cwd">
```

A scout as clients see it. `running`: its runner lives. `interrupted`: not final, its runner gone.

<a id="interface-SCOUT_ID_ENV"></a>

**`SCOUT_ID_ENV`** · `packages/agent-factory/src/agents/scouts.ts:52` · constant · ×4 files · ×7 uses

```ts
export const SCOUT_ID_ENV
```

Set on a scout's runner and child: a scout starts no scout.

<a id="interface-SCOUT_COMMIT_ENV"></a>

**`SCOUT_COMMIT_ENV`** · `packages/agent-factory/src/agents/scouts.ts:56` · constant · ×3 files · ×3 uses

```ts
export const SCOUT_COMMIT_ENV
```

<a id="interface-SCOUT_DIR_ENV"></a>

**`SCOUT_DIR_ENV`** · `packages/agent-factory/src/agents/scouts.ts:54` · constant · ×3 files · ×3 uses

```ts
export const SCOUT_DIR_ENV
```

The scout child's environment: its directory, its map's store and the commit it stamps facts with.

<a id="interface-SCOUT_MAP_STORE_ENV"></a>

**`SCOUT_MAP_STORE_ENV`** · `packages/agent-factory/src/agents/scouts.ts:55` · constant · ×3 files · ×4 uses

```ts
export const SCOUT_MAP_STORE_ENV
```

<a id="interface-cancelScouts"></a>

**`cancelScouts`** · `packages/agent-factory/src/agents/scouts.ts:340-342` · function · ×3 files · ×4 uses

```ts
export async function cancelScouts(caller: AgentCaller): Promise<void>
```

Cancels every scout of `caller` that has not ended (a cancelled task or wave).

<a id="interface-readScout"></a>

**`readScout`** · `packages/agent-factory/src/agents/scouts.ts:246-250` · function · ×3 files · ×5 uses

```ts
export async function readScout(dir: string): Promise<Scout>
```

<a id="interface-recordScoutState"></a>

**`recordScoutState`** · `packages/agent-factory/src/agents/scouts.ts:213-233` · function · ×3 files · ×8 uses

```ts
export async function recordScoutState(dir: string, state: ScoutState, error?: string): Promise<void>
```

Sets the scout's state unless it is final already; a stale read is read again.

<a id="interface-SCOUT_PLAN_ENV"></a>

**`SCOUT_PLAN_ENV`** · `packages/agent-factory/src/agents/scouts.ts:58` · constant · ×2 files · ×2 uses

```ts
export const SCOUT_PLAN_ENV
```

The store of the plan the scout was sent for; unset without a plan.

<a id="interface-realPath"></a>

**`realPath`** · `packages/agent-factory/src/agents/scouts.ts:381-387` · function · ×2 files · ×2 uses

```ts
export function realPath(path: string): string
```

`path` with its symlinks resolved; as given (absolute) when it does not exist.

<a id="interface-scoutDirs"></a>

**`scoutDirs`** · `packages/agent-factory/src/agents/scouts.ts:133-140` · function · ×2 files · ×2 uses

```ts
export async function scoutDirs(caller?: AgentCaller): Promise<string[]>
```

<a id="interface-scoutJob"></a>

**`scoutJob`** · `packages/agent-factory/src/agents/scouts.ts:253-261` · constant · ×2 files · ×3 uses

```ts
export const scoutJob: JobKind<Scout>
```

Scouts as detached jobs: the id is the scout's directory; the job ends with a final scout state.

<a id="interface-scoutView"></a>

**`scoutView`** · `packages/agent-factory/src/agents/scouts.ts:309-312` · function · ×2 files · ×3 uses

```ts
export async function scoutView(dir: string): Promise<ScoutView>
```

The scout's view; `usage.cost` in dollars, unrounded.

<a id="interface-scoutsDir"></a>

**`scoutsDir`** · `packages/agent-factory/src/agents/scouts.ts:116-118` · function · ×2 files · ×2 uses

```ts
export function scoutsDir(): string
```

<a id="interface-writtenLog"></a>

**`writtenLog`** · `packages/agent-factory/src/agents/scouts.ts:269-271` · function · ×2 files · ×3 uses

```ts
export function writtenLog(dir: string): Log<typeof written.fields>
```

The log of the scout's map writes, one item per accepted overview or note and per confirmed note path.

<a id="interface-PlanScout"></a>

**`PlanScout`** · `packages/agent-factory/src/agents/scouts.ts:357` · type · ×1 files · ×1 uses

```ts
export type PlanScout
```

A scout started for a plan, whoever started it.

<a id="interface-SCOUT_LENGTHS"></a>

**`SCOUT_LENGTHS`** · `packages/agent-factory/src/agents/scouts.ts:70` · constant · ×1 files · ×1 uses

```ts
export const SCOUT_LENGTHS
```

How long a scout's report may be; each has its budget text (`SCOUT_REPORT_BUDGETS`).

<a id="interface-SCOUT_LIMIT"></a>

**`SCOUT_LIMIT`** · `packages/agent-factory/src/agents/scouts.ts:41` · constant · ×1 files · ×1 uses

```ts
export const SCOUT_LIMIT
```

<a id="interface-SCOUT_RUNNER_PATH"></a>

**`SCOUT_RUNNER_PATH`** · `packages/agent-factory/src/agents/scouts.ts:50` · constant · ×1 files · ×1 uses

```ts
export const SCOUT_RUNNER_PATH
```

`import.meta.dirname`, not Bun's `import.meta.dir`: inside Pi the latter is not this directory.

<a id="interface-SCOUT_SNAPSHOT_REFS"></a>

**`SCOUT_SNAPSHOT_REFS`** · `packages/agent-factory/src/agents/scouts.ts:61` · constant · ×1 files · ×1 uses

```ts
export const SCOUT_SNAPSHOT_REFS
```

Where the refs of the scouts' snapshots are: each is deleted when its scout ends.

<a id="interface-SUPERVISOR_SCOUT_TIERS"></a>

**`SUPERVISOR_SCOUT_TIERS`** · `packages/agent-factory/src/agents/scouts.ts:390` · constant · ×1 files · ×1 uses

```ts
export const SUPERVISOR_SCOUT_TIERS
```

The tiers the supervisor may pick for its scouts.

<a id="interface-ScoutDeclaration"></a>

**`ScoutDeclaration`** · `packages/agent-factory/src/agents/scouts.ts:73-96` · interface · ×1 files · ×2 uses

```ts
export interface ScoutDeclaration
```

<a id="interface-ScoutLength"></a>

**`ScoutLength`** · `packages/agent-factory/src/agents/scouts.ts:71` · type · ×1 files · ×1 uses

```ts
export type ScoutLength
```

<a id="interface-directoryPath"></a>

**`directoryPath`** · `packages/agent-factory/src/agents/scouts.ts:44-47` · function · ×1 files · ×2 uses

```ts
export function directoryPath(path: string): string
```

`path` as repo-map's DirectoryPath: no leading `./`, no trailing `/`; `.` is the root ("").

<a id="interface-planScouts"></a>

**`planScouts`** · `packages/agent-factory/src/agents/scouts.ts:360-374` · function · ×1 files · ×1 uses

```ts
export async function planScouts(plan: string): Promise<PlanScout[]>
```

Every scout of `plan` (its store), oldest first.

<a id="interface-runningScouts"></a>

**`runningScouts`** · `packages/agent-factory/src/agents/scouts.ts:326-329` · function · ×1 files · ×1 uses

```ts
export async function runningScouts(caller: AgentCaller): Promise<number>
```

How many of `caller`'s scouts run now: state `running` with a live runner.

<a id="interface-scoutDir"></a>

**`scoutDir`** · `packages/agent-factory/src/agents/scouts.ts:120-122` · function · ×1 files · ×1 uses

```ts
export function scoutDir(caller: AgentCaller, id: string): string
```

<a id="interface-scoutDirOf"></a>

**`scoutDirOf`** · `packages/agent-factory/src/agents/scouts.ts:485-487` · function · ×1 files · ×1 uses

```ts
export async function scoutDirOf(id: string): Promise<string>
```

The folder of the scout whose id is `id` or starts with it.

<a id="interface-scoutFacts"></a>

**`scoutFacts`** · `packages/agent-factory/src/agents/scouts.ts:287-306` · function · ×1 files · ×1 uses

```ts
export async function scoutFacts(dir: string): Promise<Omit<ScoutView, "usage">>
```

The scout's view without its usage: reads the scout's own files, never its session.

<a id="interface-scoutSnapshotRef"></a>

**`scoutSnapshotRef`** · `packages/agent-factory/src/agents/scouts.ts:64-66` · function · ×1 files · ×2 uses

```ts
export function scoutSnapshotRef(id: string): string
```

The ref that keeps a scout's snapshot of its caller's folder alive while the scout runs.

<a id="interface-scoutTier"></a>

**`scoutTier`** · `packages/agent-factory/src/agents/scouts.ts:394-399` · function · ×1 files · ×1 uses

```ts
export function scoutTier(caller: AgentCaller["kind"], tier: unknown): Tier | undefined
```

The tier `tier` a scout of a `caller` runs on; undefined: the `scout` role's.

<a id="interface-sendScout"></a>

**`sendScout`** · `packages/agent-factory/src/agents/scouts.ts:457-482` · function · ×1 files · ×1 uses

```ts
export async function sendScout(request: ScoutRequest, env?: RunnerEnv): Promise<{ dir: string; joined: boolean }>
```

The scout for `request`: the one of its repository's map working on the concern (joined), else a new one. `dir`: the scout's directory.

<a id="interface-waitForScout"></a>

**`waitForScout`** · `packages/agent-factory/src/agents/scouts.ts:409-417` · function · ×1 files · ×2 uses

```ts
export async function waitForScout(dir: string, signal?: AbortSignal): Promise<{ scout: ScoutView; timedOut: boolean }>
```

Waits until the scout in `dir` ended or was interrupted, 15 minutes at the latest.

<a id="interface-writeScoutDeclaration"></a>

**`writeScoutDeclaration`** · `packages/agent-factory/src/agents/scouts.ts:185-192` · function · ×1 files · ×1 uses

```ts
export async function writeScoutDeclaration(dir: string, declaration: ScoutDeclaration): Promise<void>
```

<a id="interface-ScoutFold"></a>

**`ScoutFold`** · `packages/agent-factory/src/agents/scouts.ts:235-242` · interface · ×0 files · ×0 uses

```ts
export interface ScoutFold
```

<a id="interface-ScoutRequest"></a>

**`ScoutRequest`** · `packages/agent-factory/src/agents/scouts.ts:433-444` · type · ×0 files · ×0 uses

```ts
export type ScoutRequest
```

`repo`: the primary checkout of `dir`. `waveOverrides`: the settings of the wave whose models it runs on, null: the repository's.
`tier`: the supervisor's pick (`scoutTier`); absent: the `scout` role's. `writes`: directories, as given. `length`: default normal.

<a id="interface-cancelScout"></a>

**`cancelScout`** · `packages/agent-factory/src/agents/scouts.ts:332-337` · function · ×0 files · ×0 uses

```ts
export async function cancelScout(dir: string): Promise<void>
```

Cancels the scout in `dir` unless it ended: state `cancelled`, then its runner (and the child) stopped.

<a id="interface-scoutLockPath"></a>

**`scoutLockPath`** · `packages/agent-factory/src/agents/scouts.ts:125-127` · function · ×0 files · ×0 uses

```ts
export function scoutLockPath(dir: string): string
```

The scout runner's pid lock.

<a id="interface-scoutLog"></a>

**`scoutLog`** · `packages/agent-factory/src/agents/scouts.ts:170-172` · function · ×0 files · ×0 uses

```ts
export function scoutLog(dir: string): Log<typeof scout.fields>
```

<a id="interface-startScout"></a>

**`startScout`** · `packages/agent-factory/src/agents/scouts.ts:345-354` · function · ×0 files · ×0 uses

```ts
export async function startScout(declaration: ScoutDeclaration, env: RunnerEnv = process.env): Promise<string>
```

Writes the scout's record (`queued`) under its lock and starts its runner; a runner that does not start records `failed`. Resolves with its directory.
