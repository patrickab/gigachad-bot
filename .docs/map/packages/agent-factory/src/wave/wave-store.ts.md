# `packages/agent-factory/src/wave/wave-store.ts`

Stores waves on disk: each wave's event log and state, the index of recent waves, and the poke that wakes its runner.

Every part of the factory that reads or changes a wave (a group of tasks built and merged together) goes through this file. A wave is an append-only log of events; its current state is folded from them and kept beside the log, so a reader replays it only when the kept state is missing, behind the log or of another version. After a change, a caller pokes the wave, which starts its background runner or tells the live one to look again.

Consumes:
- memory-store's log primitive: its lock, compare-and-append and kept fold
- The event rules of wave-record.ts, which turn events into the wave's state
- The plan's memory store, when it exists, as the place of the wave's home; else the factory home
- The current release's factory root, from which every new wave runner starts whichever release the poking process runs

Provides:
- Compare-and-append: a function given to the append sees the state under the log's lock, so its checks cannot be raced
- Listing without reading every wave ever written: by default open waves plus final ones written to in the last 24 hours
- Lookup of a wave by id, unique id prefix, or tag (the newest wave of that tag not cancelled)
- A change marker per wave in the waves directory, rewritten after every append to an existing wave (its declaration writes none), for the notifier to watch
- A checked poke for a wave's start, retry and added tasks: it fails, naming the release, when the new runner ends before it looked at the wave
- A listing for views that leaves out a wave whose log this release cannot fold and names it with the reason; the plain listing and a read by id throw it

Invariants:
- The first log action is the wave's declaration, every later one a wave event
- The kept fold's version must be raised whenever the event rules or the state's shape change, else waves keep a state folded by the old rules
- The index is updated after the append under its own lock, never under the log's lock
- A function given to the append must not append to the same wave: it would wait on the lock it runs inside
- A poke writes its marker before it tries the lock, so a runner about to end still finds it
- A runner clears the poke marker when it looks at the wave; a checked poke counts a new runner gone with the marker still there as not started
- Code that decides that a branch, folder or wave is free or gone uses the listing that throws on an unreadable wave, never the one for views

State:
- The wave's home (<plan store>/run/waves/<tag>/<id 8>, or <factory home>/homes/<tag>/<id 8>): log, kept fold, syncs, reviews, sessions
- The waves directory (<factory home>/waves): a link to each home, the runner's output log, lock, change and poke markers, and index/<repo>.json

Facts:
- A failing index update makes the append throw although its events are already written
- The removal here deletes only the wave's link, index entry, runner log, lock and markers; before it the `waves.remove` action deletes the tasks and a merged or still empty branch, and the home stays
- The link to the home is created last, so a wave becomes visible only once its declaration is written
- Target syncs lie in syncs.jsonl, not in the wave log: an older release's fold throws on an unknown event kind
- The runner's output log <id>.log is not the wave's event log wave.jsonl
- The plain poke does not wait for the new runner: one that dies at once goes unnoticed there
- A checked poke returns at once when a live runner holds the wave: that runner may be in a long step before it clears the marker
- A plan's waves are found through the links that lead to homes in its store, so an unreadable one is not missed; a removed wave's home has no link

## Directory

- [`packages/agent-factory/src/wave/`](../wave.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/card.ts`](../base/card.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](../base/lock.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](../base/settings.ts.md)
- [`packages/agent-factory/src/base/spawn.ts`](../base/spawn.ts.md)
- [`packages/agent-factory/src/base/store.ts`](../base/store.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/pool/pi-slots-folder.ts`](../pool/pi-slots-folder.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](../task/tasks.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](wave-record.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-tasks.ts`](../actions/actions-tasks.ts.md)
- [`packages/agent-factory/src/actions/actions-waves.ts`](../actions/actions-waves.ts.md)
- [`packages/agent-factory/src/actions/factory-tool.ts`](../actions/factory-tool.ts.md)
- [`packages/agent-factory/src/central/central-test-kit.ts`](../central/central-test-kit.ts.md)
- [`packages/agent-factory/src/notify/decisions.ts`](../notify/decisions.ts.md)
- [`packages/agent-factory/src/notify/notice-look.ts`](../notify/notice-look.ts.md)
- [`packages/agent-factory/src/notify/notify.ts`](../notify/notify.ts.md)
- [`packages/agent-factory/src/pi/agent-tools.ts`](../pi/agent-tools.ts.md)
- [`packages/agent-factory/src/pi/notifier.ts`](../pi/notifier.ts.md)
- [`packages/agent-factory/src/pi/reviewer-tool.ts`](../pi/reviewer-tool.ts.md)
- [`packages/agent-factory/src/pi/task-session.ts`](../pi/task-session.ts.md)
- [`packages/agent-factory/src/plan/architect-runner.ts`](../plan/architect-runner.ts.md)
- [`packages/agent-factory/src/plan/owner-notes.ts`](../plan/owner-notes.ts.md)
- [`packages/agent-factory/src/plan/plan-approval.ts`](../plan/plan-approval.ts.md)
- [`packages/agent-factory/src/plan/plan-due.ts`](../plan/plan-due.ts.md)
- [`packages/agent-factory/src/plan/plan-landing.ts`](../plan/plan-landing.ts.md)
- [`packages/agent-factory/src/plan/plan-points.ts`](../plan/plan-points.ts.md)
- [`packages/agent-factory/src/plan/plan-stage.ts`](../plan/plan-stage.ts.md)
- [`packages/agent-factory/src/plan/plan-standing.ts`](../plan/plan-standing.ts.md)
- [`packages/agent-factory/src/plan/plan-store.ts`](../plan/plan-store.ts.md)
- [`packages/agent-factory/src/plan/sync-facts.ts`](../plan/sync-facts.ts.md)
- [`packages/agent-factory/src/scenarios/scenario-kit.ts`](../scenarios/scenario-kit.ts.md)
- [`packages/agent-factory/src/stats/insights.ts`](../stats/insights.ts.md)
- [`packages/agent-factory/src/stats/plan-report.ts`](../stats/plan-report.ts.md)
- [`packages/agent-factory/src/task/core-test-kit.ts`](../task/core-test-kit.ts.md)
- [`packages/agent-factory/src/task/runner.ts`](../task/runner.ts.md)
- [`packages/agent-factory/src/views/brainstorm-answer.ts`](../views/brainstorm-answer.ts.md)
- [`packages/agent-factory/src/views/plan-answer.ts`](../views/plan-answer.ts.md)
- [`packages/agent-factory/src/views/plan-card.ts`](../views/plan-card.ts.md)
- [`packages/agent-factory/src/views/tree-input.ts`](../views/tree-input.ts.md)
- [`packages/agent-factory/src/views/view-fixtures.ts`](../views/view-fixtures.ts.md)
- [`packages/agent-factory/src/views/view-rows.ts`](../views/view-rows.ts.md)
- [`packages/agent-factory/src/views/wave-answers.ts`](../views/wave-answers.ts.md)
- [`packages/agent-factory/src/wave/contracts.ts`](contracts.ts.md)
- [`packages/agent-factory/src/wave/gates-prove-runner.ts`](gates-prove-runner.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](orchestrator.ts.md)
- [`packages/agent-factory/src/wave/release-promotion.ts`](release-promotion.ts.md)
- [`packages/agent-factory/src/wave/review-each.ts`](review-each.ts.md)
- [`packages/agent-factory/src/wave/scout-caller.ts`](scout-caller.ts.md)
- [`packages/agent-factory/src/wave/wave-build.ts`](wave-build.ts.md)
- [`packages/agent-factory/src/wave/wave-cancel.ts`](wave-cancel.ts.md)
- [`packages/agent-factory/src/wave/wave-declare.ts`](wave-declare.ts.md)
- [`packages/agent-factory/src/wave/wave-kept.ts`](wave-kept.ts.md)
- [`packages/agent-factory/src/wave/wave-message.ts`](wave-message.ts.md)
- [`packages/agent-factory/src/wave/wave-process.ts`](wave-process.ts.md)
- [`packages/agent-factory/src/wave/wave-proof-gate.ts`](wave-proof-gate.ts.md)
- [`packages/agent-factory/src/wave/wave-queue.ts`](wave-queue.ts.md)
- [`packages/agent-factory/src/wave/wave-remove.ts`](wave-remove.ts.md)
- [`packages/agent-factory/src/wave/wave-retry.ts`](wave-retry.ts.md)
- [`packages/agent-factory/src/wave/wave-review.ts`](wave-review.ts.md)
- [`packages/agent-factory/src/wave/wave-runner.ts`](wave-runner.ts.md)
- [`packages/agent-factory/src/wave/wave-sync.ts`](wave-sync.ts.md)
- [`packages/agent-factory/src/wave/wave-table.ts`](wave-table.ts.md)
- [`packages/agent-factory/src/wave/wave-task-start.ts`](wave-task-start.ts.md)
- [`packages/agent-factory/src/wave/wave-task-steps.ts`](wave-task-steps.ts.md)
- [`packages/agent-factory/src/wave/wave-test-kit.ts`](wave-test-kit.ts.md)
- [`packages/agent-factory/src/wave/wave-update.ts`](wave-update.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](wave-views.ts.md)
- [`packages/agent-factory/src/wave/wave-wait.ts`](wave-wait.ts.md)
- [`packages/agent-factory/src/workspace/runner-test-kit.ts`](../workspace/runner-test-kit.ts.md)
- [`packages/agent-factory/src/workspace/target-moved-runner.ts`](../workspace/target-moved-runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`listWaves`](#interface-listWaves) | function | ×30 | ×41 | The waves `filter` chooses (`WaveFilter`), oldest first; waves declared in the same millisecond by id (stable, not… | `packages/agent-factory/src/wave/wave-store.ts:295-305` |
| [`readWave`](#interface-readWave) | function | ×25 | ×44 | The wave's file. A missing wave is a `not_found` `FactoryError`; a log without its declaration an `Error` naming it. | `packages/agent-factory/src/wave/wave-store.ts:284-289` |
| [`appendWaveEvents`](#interface-appendWaveEvents) | function | ×18 | ×29 | Appends events to an existing wave in one write under its log's lock. `events` may be a function of the wave's fold… | `packages/agent-factory/src/wave/wave-store.ts:246-261` |
| [`findWave`](#interface-findWave) | function | ×14 | ×18 | The wave `name` names: its id or a unique prefix of it, else its tag (the newest wave carrying it that is not… | `packages/agent-factory/src/wave/wave-store.ts:477-486` |
| [`planNameOf`](#interface-planNameOf) | function | ×14 | ×21 | The plan name of a store `&lt;repo dir>/&lt;plan name>`. | `packages/agent-factory/src/wave/wave-store.ts:328-330` |
| [`pokeWave`](#interface-pokeWave) | function | ×12 | ×15 | Makes the wave's runner look at the wave: the marker, then a new runner with `env` (default `process.env`) unless a… | `packages/agent-factory/src/wave/wave-store.ts:95-97` |
| [`noteToSupervisor`](#interface-noteToSupervisor) | function | ×9 | ×18 | A word to the supervisor, the reviewer's `notify_supervisor` when `by` is absent: one `note` event, which `notify.ts`… | `packages/agent-factory/src/wave/wave-store.ts:494-496` |
| [`liveWaveRunners`](#interface-liveWaveRunners) | function | ×8 | ×8 | The wave's live runner: the holder of its lock (`lockRunner`), named by the wave id; as a list. | `packages/agent-factory/src/wave/wave-store.ts:139-142` |
| [`appendWaveEvent`](#interface-appendWaveEvent) | function | ×6 | ×11 | Appends one event to an existing wave. Returns the event as written. | `packages/agent-factory/src/wave/wave-store.ts:235-238` |
| [`stopWaveRunners`](#interface-stopWaveRunners) | function | ×5 | ×5 | Ends the wave's runners (SIGTERM: the runner cancels its commands and lets the lock go). | `packages/agent-factory/src/wave/wave-store.ts:145-147` |
| [`waveDir`](#interface-waveDir) | function | ×5 | ×5 | The wave's entry in `wavesDir()`: a link to its home. | `packages/agent-factory/src/wave/wave-store.ts:58-60` |
| [`storeDependencies`](#interface-storeDependencies) | function | ×4 | ×4 | The plan store's dependencies: those of its most recently declared wave that has any; [] when none has. | `packages/agent-factory/src/wave/wave-store.ts:339-343` |
| [`waveLockPath`](../base/settings.ts.md#interface-waveLockPath) | re-export | ×4 | ×6 | from packages/agent-factory/src/base/settings.ts | `packages/agent-factory/src/wave/wave-store.ts:41` |
| [`waveSlotDependencies`](#interface-waveSlotDependencies) | function | ×4 | ×4 | The `.deps` links of a wave's pi-slots: its declaration's dependencies as shared checkouts of its plan; undefined… | `packages/agent-factory/src/wave/wave-store.ts:333-336` |
| [`createWave`](#interface-createWave) | function | ×3 | ×6 | Makes a new wave's home with its log holding its declaration and its index entry, then links it from `wavesDir()`.… | `packages/agent-factory/src/wave/wave-store.ts:221-232` |
| [`lockWave`](#interface-lockWave) | function | ×3 | ×4 | Takes the wave runner's lock for this process: a `busy` FactoryError while a live runner holds it. | `packages/agent-factory/src/wave/wave-store.ts:87-89` |
| [`pokeWaveRunner`](#interface-pokeWaveRunner) | function | ×3 | ×4 | Pokes the wave's runner and waits until a new one looked at the wave; one that cannot start or ends before that is… | `packages/agent-factory/src/wave/wave-store.ts:117-124` |
| [`wavePokePath`](#interface-wavePokePath) | function | ×3 | ×4 | The poke marker: present while a poke has not been looked at yet. | `packages/agent-factory/src/wave/wave-store.ts:77-79` |
| [`waveRecords`](#interface-waveRecords) | function | ×3 | ×3 | The records of the wave's tasks (those it started and that were not removed). | `packages/agent-factory/src/wave/wave-store.ts:489-491` |
| [`readWaveSyncs`](#interface-readWaveSyncs) | function | ×2 | ×2 | Oldest first; [] when none. | `packages/agent-factory/src/wave/wave-store.ts:279-281` |
| [`removeWave`](#interface-removeWave) | function | ×2 | ×2 | Removes the wave's link, its index entry, its runner log, its lock, its change and poke markers. Its home, tasks and… | `packages/agent-factory/src/wave/wave-store.ts:448-459` |
| [`waveReviewsDir`](#interface-waveReviewsDir) | function | ×2 | ×4 | The reviewer's sessions and patch files of the wave. | `packages/agent-factory/src/wave/wave-store.ts:82-84` |
| [`RECENT_WAVES_MS`](#interface-RECENT_WAVES_MS) | constant | ×1 | ×1 | How long a final wave, from its last write, stays in the default listing and in its repository's index. | `packages/agent-factory/src/wave/wave-store.ts:159` |
| [`appendWaveSync`](#interface-appendWaveSync) | function | ×1 | ×1 |  | `packages/agent-factory/src/wave/wave-store.ts:274-276` |
| [`clearPoke`](#interface-clearPoke) | function | ×1 | ×1 |  | `packages/agent-factory/src/wave/wave-store.ts:149-151` |
| [`readWaveFolds`](#interface-readWaveFolds) | function | ×1 | ×1 | The kept fold of every wave linked from `wavesDir()`: one read of its kept fold each while current. A dangling link is… | `packages/agent-factory/src/wave/wave-store.ts:369-375` |
| [`wavePath`](#interface-wavePath) | function | ×1 | ×2 |  | `packages/agent-factory/src/wave/wave-store.ts:62-64` |
| [`wavesDir`](../base/settings.ts.md#interface-wavesDir) | re-export | ×1 | ×1 | from packages/agent-factory/src/base/settings.ts | `packages/agent-factory/src/wave/wave-store.ts:41` |
| [`WaveFilter`](#interface-WaveFilter) | type | ×0 | ×0 | Which waves `listWaves` reads. | `packages/agent-factory/src/wave/wave-store.ts:193` |
| [`WaveSync`](#interface-WaveSync) | interface | ×0 | ×0 | A move of the wave's central branch its tasks sync to (contract target-sync). | `packages/agent-factory/src/wave/wave-store.ts:264-270` |
| [`isWaveId`](#interface-isWaveId) | function | ×0 | ×0 |  | `packages/agent-factory/src/wave/wave-store.ts:46-48` |
| [`rebuildWaveState`](#interface-rebuildWaveState) | function | ×0 | ×0 | Replays the wave's whole log into its kept fold and index entry, for a script that rewrote the log underneath while… | `packages/agent-factory/src/wave/wave-store.ts:465-471` |
| [`waveChangedPath`](#interface-waveChangedPath) | function | ×0 | ×0 | Rewritten empty after every append to the wave's log (`appendWaveEvents`): a watch of `wavesDir()` hears it. | `packages/agent-factory/src/wave/wave-store.ts:72-74` |
| [`waveHome`](#interface-waveHome) | function | ×0 | ×0 | A new wave's home: `&lt;store>/run/waves/&lt;tag>/&lt;id 8>` when its plan's store exists, else `&lt;factory home>/homes/&lt;tag>/&lt;id… | `packages/agent-factory/src/wave/wave-store.ts:51-55` |
| [`waveLogPath`](#interface-waveLogPath) | function | ×0 | ×0 | Where the detached runner of a wave writes its stdout and stderr. | `packages/agent-factory/src/wave/wave-store.ts:67-69` |

<a id="interface-listWaves"></a>

**`listWaves`** · `packages/agent-factory/src/wave/wave-store.ts:295-305` · function · ×30 files · ×41 uses

```ts
export async function listWaves(filter: WaveFilter = {}): Promise<WaveFile[]>
```

The waves `filter` chooses (`WaveFilter`), oldest first; waves declared in the same millisecond by id (stable, not
their declaration order), never in the varying order the directories are read in. A wave whose link dangles is left out.

<a id="interface-readWave"></a>

**`readWave`** · `packages/agent-factory/src/wave/wave-store.ts:284-289` · function · ×25 files · ×44 uses

```ts
export async function readWave(id: string): Promise<WaveFile>
```

The wave's file. A missing wave is a `not_found` `FactoryError`; a log without its declaration an `Error` naming it.

<a id="interface-appendWaveEvents"></a>

**`appendWaveEvents`** · `packages/agent-factory/src/wave/wave-store.ts:246-261` · function · ×18 files · ×29 uses

```ts
export async function appendWaveEvents(id: string, events: NewWaveEvent[] | ((fold: WaveFold) => NewWaveEvent[] | null | Promise<NewWaveEvent[] | null>)): Promise<WaveEvent[] | null>
```

Appends events to an existing wave in one write under its log's lock. `events` may be a function of the wave's fold
read under that lock (a compare-and-append): it returns the events, or null to append nothing; it may throw, and it
never appends to the same wave (it would wait on the lock it runs inside). Returns the events as written, null when
the function returned null.

<a id="interface-findWave"></a>

**`findWave`** · `packages/agent-factory/src/wave/wave-store.ts:477-486` · function · ×14 files · ×18 uses

```ts
export async function findWave(name: string): Promise<WaveFile>
```

The wave `name` names: its id or a unique prefix of it, else its tag (the newest wave carrying it that is not
cancelled, as `after` resolves one). An id prefix wins over a tag: only a name no id starts with reads every wave.

<a id="interface-planNameOf"></a>

**`planNameOf`** · `packages/agent-factory/src/wave/wave-store.ts:328-330` · function · ×14 files · ×21 uses

```ts
export function planNameOf(store: string): string
```

The plan name of a store `<repo dir>/<plan name>`.

<a id="interface-pokeWave"></a>

**`pokeWave`** · `packages/agent-factory/src/wave/wave-store.ts:95-97` · function · ×12 files · ×15 uses

```ts
export async function pokeWave(id: string, env?: RunnerEnv): Promise<boolean>
```

Makes the wave's runner look at the wave: the marker, then a new runner with `env` (default `process.env`) unless a
live one holds the wave's lock. Resolves with true when it started a runner.

<a id="interface-noteToSupervisor"></a>

**`noteToSupervisor`** · `packages/agent-factory/src/wave/wave-store.ts:494-496` · function · ×9 files · ×18 uses

```ts
export async function noteToSupervisor(waveId: string, text: string, taskId: string | null, by?: "orchestrator" | "plan" | "plan_failed" | "retry" | "stranded", card?: FactoryCard, ask?: DecisionAsk): Promise<void>
```

A word to the supervisor, the reviewer's `notify_supervisor` when `by` is absent: one `note` event, which `notify.ts` turns into one notice to the wave's origin.

<a id="interface-liveWaveRunners"></a>

**`liveWaveRunners`** · `packages/agent-factory/src/wave/wave-store.ts:139-142` · function · ×8 files · ×8 uses

```ts
export async function liveWaveRunners(id: string): Promise<number[]>
```

The wave's live runner: the holder of its lock (`lockRunner`), named by the wave id; as a list.

<a id="interface-appendWaveEvent"></a>

**`appendWaveEvent`** · `packages/agent-factory/src/wave/wave-store.ts:235-238` · function · ×6 files · ×11 uses

```ts
export async function appendWaveEvent(id: string, event: NewWaveEvent): Promise<WaveEvent>
```

Appends one event to an existing wave. Returns the event as written.

<a id="interface-stopWaveRunners"></a>

**`stopWaveRunners`** · `packages/agent-factory/src/wave/wave-store.ts:145-147` · function · ×5 files · ×5 uses

```ts
export function stopWaveRunners(id: string): Promise<void>
```

Ends the wave's runners (SIGTERM: the runner cancels its commands and lets the lock go).

<a id="interface-waveDir"></a>

**`waveDir`** · `packages/agent-factory/src/wave/wave-store.ts:58-60` · function · ×5 files · ×5 uses

```ts
export function waveDir(id: string): string
```

The wave's entry in `wavesDir()`: a link to its home.

<a id="interface-storeDependencies"></a>

**`storeDependencies`** · `packages/agent-factory/src/wave/wave-store.ts:339-343` · function · ×4 files · ×4 uses

```ts
export async function storeDependencies(store: string): Promise<WaveDependency[]>
```

The plan store's dependencies: those of its most recently declared wave that has any; [] when none has.

<a id="interface-waveLockPath"></a>

**`waveLockPath`** · `packages/agent-factory/src/wave/wave-store.ts:41` · re-export · ×4 files · ×6 uses

Defined in [`packages/agent-factory/src/base/settings.ts`](../base/settings.ts.md#interface-waveLockPath)

<a id="interface-waveSlotDependencies"></a>

**`waveSlotDependencies`** · `packages/agent-factory/src/wave/wave-store.ts:333-336` · function · ×4 files · ×4 uses

```ts
export function waveSlotDependencies(wave: Pick<WaveDeclaration, "plan" | "dependencies">): SlotDependencies | undefined
```

The `.deps` links of a wave's pi-slots: its declaration's dependencies as shared checkouts of its plan; undefined without a plan.

<a id="interface-createWave"></a>

**`createWave`** · `packages/agent-factory/src/wave/wave-store.ts:221-232` · function · ×3 files · ×6 uses

```ts
export async function createWave(declaration: WaveDeclaration): Promise<void>
```

Makes a new wave's home with its log holding its declaration and its index entry, then links it from `wavesDir()`. Throws when the wave exists.

<a id="interface-lockWave"></a>

**`lockWave`** · `packages/agent-factory/src/wave/wave-store.ts:87-89` · function · ×3 files · ×4 uses

```ts
export async function lockWave(id: string): Promise<void>
```

Takes the wave runner's lock for this process: a `busy` FactoryError while a live runner holds it.

<a id="interface-pokeWaveRunner"></a>

**`pokeWaveRunner`** · `packages/agent-factory/src/wave/wave-store.ts:117-124` · function · ×3 files · ×4 uses

```ts
export async function pokeWaveRunner(id: string, env?: RunnerEnv): Promise<void>
```

Pokes the wave's runner and waits until a new one looked at the wave; one that cannot start or ends before that is `failed`, naming its release.

<a id="interface-wavePokePath"></a>

**`wavePokePath`** · `packages/agent-factory/src/wave/wave-store.ts:77-79` · function · ×3 files · ×4 uses

```ts
export function wavePokePath(id: string): string
```

The poke marker: present while a poke has not been looked at yet.

<a id="interface-waveRecords"></a>

**`waveRecords`** · `packages/agent-factory/src/wave/wave-store.ts:489-491` · function · ×3 files · ×3 uses

```ts
export async function waveRecords(id: string): Promise<TaskRecord[]>
```

The records of the wave's tasks (those it started and that were not removed).

<a id="interface-readWaveSyncs"></a>

**`readWaveSyncs`** · `packages/agent-factory/src/wave/wave-store.ts:279-281` · function · ×2 files · ×2 uses

```ts
export async function readWaveSyncs(waveId: string): Promise<WaveSync[]>
```

Oldest first; [] when none.

<a id="interface-removeWave"></a>

**`removeWave`** · `packages/agent-factory/src/wave/wave-store.ts:448-459` · function · ×2 files · ×2 uses

```ts
export async function removeWave(id: string): Promise<void>
```

Removes the wave's link, its index entry, its runner log, its lock, its change and poke markers. Its home, tasks and central branch stay.

<a id="interface-waveReviewsDir"></a>

**`waveReviewsDir`** · `packages/agent-factory/src/wave/wave-store.ts:82-84` · function · ×2 files · ×4 uses

```ts
export function waveReviewsDir(id: string): string
```

The reviewer's sessions and patch files of the wave.

<a id="interface-RECENT_WAVES_MS"></a>

**`RECENT_WAVES_MS`** · `packages/agent-factory/src/wave/wave-store.ts:159` · constant · ×1 files · ×1 uses

```ts
export const RECENT_WAVES_MS
```

How long a final wave, from its last write, stays in the default listing and in its repository's index.

<a id="interface-appendWaveSync"></a>

**`appendWaveSync`** · `packages/agent-factory/src/wave/wave-store.ts:274-276` · function · ×1 files · ×1 uses

```ts
export async function appendWaveSync(waveId: string, sync: WaveSync): Promise<void>
```

<a id="interface-clearPoke"></a>

**`clearPoke`** · `packages/agent-factory/src/wave/wave-store.ts:149-151` · function · ×1 files · ×1 uses

```ts
export async function clearPoke(id: string): Promise<void>
```

<a id="interface-readWaveFolds"></a>

**`readWaveFolds`** · `packages/agent-factory/src/wave/wave-store.ts:369-375` · function · ×1 files · ×1 uses

```ts
export async function readWaveFolds(): Promise<WaveFold[]>
```

The kept fold of every wave linked from `wavesDir()`: one read of its kept fold each while current. A dangling link is left out.

<a id="interface-wavePath"></a>

**`wavePath`** · `packages/agent-factory/src/wave/wave-store.ts:62-64` · function · ×1 files · ×2 uses

```ts
export function wavePath(id: string): string
```

<a id="interface-wavesDir"></a>

**`wavesDir`** · `packages/agent-factory/src/wave/wave-store.ts:41` · re-export · ×1 files · ×1 uses

Defined in [`packages/agent-factory/src/base/settings.ts`](../base/settings.ts.md#interface-wavesDir)

<a id="interface-WaveFilter"></a>

**`WaveFilter`** · `packages/agent-factory/src/wave/wave-store.ts:193` · type · ×0 files · ×0 uses

```ts
export type WaveFilter
```

Which waves `listWaves` reads.
- `scope`: `open` the index's open waves, `recent` (default) those and the final ones last written within `RECENT_WAVES_MS`,
  `all` every wave linked from `wavesDir()`
- `plan`, `ids`: those waves whatever `scope` says; `repo`, `tag` (and `plan`, `ids` when both are given) narrow

<a id="interface-WaveSync"></a>

**`WaveSync`** · `packages/agent-factory/src/wave/wave-store.ts:264-270` · interface · ×0 files · ×0 uses

```ts
export interface WaveSync
```

A move of the wave's central branch its tasks sync to (contract target-sync).

<a id="interface-isWaveId"></a>

**`isWaveId`** · `packages/agent-factory/src/wave/wave-store.ts:46-48` · function · ×0 files · ×0 uses

```ts
export function isWaveId(id: string): boolean
```

<a id="interface-rebuildWaveState"></a>

**`rebuildWaveState`** · `packages/agent-factory/src/wave/wave-store.ts:465-471` · function · ×0 files · ×0 uses

```ts
export async function rebuildWaveState(id: string): Promise<WaveFold>
```

Replays the wave's whole log into its kept fold and index entry, for a script that rewrote the log underneath while
nothing appends to it (`scripts/migrate-wave-specifications.ts`). Returns the fold.

<a id="interface-waveChangedPath"></a>

**`waveChangedPath`** · `packages/agent-factory/src/wave/wave-store.ts:72-74` · function · ×0 files · ×0 uses

```ts
export function waveChangedPath(id: string): string
```

Rewritten empty after every append to the wave's log (`appendWaveEvents`): a watch of `wavesDir()` hears it.

<a id="interface-waveHome"></a>

**`waveHome`** · `packages/agent-factory/src/wave/wave-store.ts:51-55` · function · ×0 files · ×0 uses

```ts
export function waveHome(wave: { id: string; tag: string; plan: string | null }): string
```

A new wave's home: `<store>/run/waves/<tag>/<id 8>` when its plan's store exists, else `<factory home>/homes/<tag>/<id 8>`.

<a id="interface-waveLogPath"></a>

**`waveLogPath`** · `packages/agent-factory/src/wave/wave-store.ts:67-69` · function · ×0 files · ×0 uses

```ts
export function waveLogPath(id: string): string
```

Where the detached runner of a wave writes its stdout and stderr.
