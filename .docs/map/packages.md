# `packages`

Self-contained packages the app builds on: agent factory and control, model calls, merging, stored knowledge and more.

Each package solves one problem behind an interface of its own, so that more than one program can use it: the app runs its agents through harness-bridge, for example, and so does the agent factory.

genai-host, the app's local service for models and agents, takes model calls from completion-bridge, agent threads from harness-bridge and the user's long-term memory from memory-store. agent-catalogues finds and downloads the agents, skills and connectors the app's store offers, for genai-host to install into harness-bridge's library. The agent factory, which has agents code changes in the background, stands beside the app: it is installed as a command from promoted releases, so a change to its code takes effect there only after a promotion. merge-queue owns how merges into one git branch take turns, share check runs and move the branch, while what the checks are and what lands stay with its caller. machine-settings answers what differs per machine, such as its core count, and whether the machine is short of CPU or memory, to TypeScript code as an import and to other callers as a command.

## Where to change

- Support another coding agent program: `packages/harness-bridge`
- Reach language models another way, or change what happens when an allowance is used up: `packages/completion-bridge`
- Change the repository map or what agents remember about the user: `packages/memory-store`
- Add a value that differs per machine, change its default, or change when a machine is scarce: `packages/machine-settings`
- Offer another source of agents, skills or connectors: `packages/agent-catalogues`

## Parent

- [`.`](../module-map.md)

## Contents

| Name                                                  | Description |
| ----------------------------------------------------- | --- |
| [`agent-catalogues/`](packages/agent-catalogues.md)   | Package that finds and downloads the agents, skills and connectors the app's store offers. |
| [`agent-factory/`](packages/agent-factory.md)         | The agent factory: runs coding agents in the background, checks their work and merges it into a repository. |
| [`completion-bridge/`](packages/completion-bridge.md) | Package that runs the app's chat completions, model list and provider quota through Pi's model library and logins. |
| [`harness-bridge/`](packages/harness-bridge.md)       | Package through which apps configure, run and follow coding agents without depending on one agent program. |
| [`machine-settings/`](packages/machine-settings.md)   | Package that answers what differs per machine, such as its core limits, and whether it is short of CPU or memory. |
| [`memory-store/`](packages/memory-store.md)           | Package for what agents remember: file-based memory, repository map, memory about the user, exploration findings. |
| [`merge-queue/`](packages/merge-queue.md)             | Package that merges work into a git branch: merges take turns in a queue and can share one run of the checks. |

## Imports from

- [`src/frontend/lib/`](src/frontend/lib.md)
- [`src/frontend/lib/repo-map/`](src/frontend/lib/repo-map.md)

## Imported by

- [`factory/`](factory.md)
- [`src/frontend/lib/domain/`](src/frontend/lib/domain.md)
- [`src/frontend/lib/repo-map/`](src/frontend/lib/repo-map.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FileState`](packages/memory-store/ts/repo_map/notes/types.ts.md#interface-FileState) | type | ×8 | ×11 |  | `packages/memory-store/ts/repo_map/notes/types.ts:5` |
| [`MapGraph`](packages/memory-store/ts/repo_map/visualize/types.ts.md#interface-MapGraph) | interface | ×8 | ×11 |  | `packages/memory-store/ts/repo_map/visualize/types.ts:35-45` |
| [`NodePage`](packages/memory-store/ts/repo_map/visualize/types.ts.md#interface-NodePage) | type | ×5 | ×7 | A node's map view at detail "full" without folder IDs: `full` and `interfaces` are present. | `packages/memory-store/ts/repo_map/visualize/types.ts:56` |
| [`ExplorerEvent`](packages/memory-store/ts/repo_map/visualize/types.ts.md#interface-ExplorerEvent) | type | ×4 | ×5 |  | `packages/memory-store/ts/repo_map/visualize/types.ts:98-108` |
| [`SelectionSource`](packages/memory-store/ts/repo_map/visualize/types.ts.md#interface-SelectionSource) | type | ×4 | ×3 | Who changed the selection; the canvas moves its camera for every source but "canvas". | `packages/memory-store/ts/repo_map/visualize/types.ts:96` |
| [`DirectoryPage`](packages/memory-store/ts/repo_map/visualize/types.ts.md#interface-DirectoryPage) | type | ×3 | ×2 |  | `packages/memory-store/ts/repo_map/visualize/types.ts:53` |
| [`FileInterface`](packages/memory-store/ts/repo_map/notes/types.ts.md#interface-FileInterface) | interface | ×3 | ×1 | A name a file offers, exported or imported by another file, with its importers. | `packages/memory-store/ts/repo_map/notes/types.ts:106-130` |
| [`MapNode`](packages/memory-store/ts/repo_map/visualize/types.ts.md#interface-MapNode) | type | ×3 | ×5 |  | `packages/memory-store/ts/repo_map/visualize/types.ts:26` |
| [`SearchIndex`](packages/memory-store/ts/repo_map/visualize/types.ts.md#interface-SearchIndex) | interface | ×3 | ×2 |  | `packages/memory-store/ts/repo_map/visualize/types.ts:66-70` |
| [`FileNode`](packages/memory-store/ts/repo_map/visualize/types.ts.md#interface-FileNode) | interface | ×2 | ×1 |  | `packages/memory-store/ts/repo_map/visualize/types.ts:16-20` |
| [`SearchEntry`](packages/memory-store/ts/repo_map/visualize/types.ts.md#interface-SearchEntry) | interface | ×2 | ×3 |  | `packages/memory-store/ts/repo_map/visualize/types.ts:58-64` |
| [`AgentLaunch`](packages/agent-factory/src/answers.ts.md#interface-AgentLaunch) | interface | ×1 | ×2 | One agent launch as recorded: the tier picked, the model id that tier resolved to then, the thinking level passed. | `packages/agent-factory/src/answers.ts:42-48` |
| [`EntryDraft`](packages/agent-factory/src/task/state.ts.md#interface-EntryDraft) | type | ×1 | ×1 |  | `packages/agent-factory/src/task/state.ts:221` |
| [`Evidence`](packages/memory-store/ts/exploration/report-tool.ts.md#interface-Evidence) | re-export | ×1 | ×3 | from packages/memory-store/ts/exploration/report-tool.ts | `packages/memory-store/ts/exploration/index.ts:30` |
| [`Evidence`](packages/memory-store/ts/exploration/report-tool.ts.md#interface-Evidence) | type | ×1 | ×3 |  | `packages/memory-store/ts/exploration/report-tool.ts:18` |
| [`Explanation`](packages/memory-store/ts/exploration/records.ts.md#interface-Explanation) | re-export | ×1 | ×2 | from packages/memory-store/ts/exploration/records.ts | `packages/memory-store/ts/exploration/index.ts:24` |
| [`Explanation`](packages/memory-store/ts/exploration/records.ts.md#interface-Explanation) | type | ×1 | ×2 | A finding in plain words, for a person who does not know the code. | `packages/memory-store/ts/exploration/records.ts:31` |
| [`FindingOutcome`](packages/memory-store/ts/exploration/explainer.ts.md#interface-FindingOutcome) | type | ×1 | ×2 | An optional field that is null is the same as one left out. | `packages/memory-store/ts/exploration/explainer.ts:34` |
| [`FindingOutcome`](packages/memory-store/ts/exploration/explainer.ts.md#interface-FindingOutcome) | re-export | ×1 | ×2 | from packages/memory-store/ts/exploration/explainer.ts | `packages/memory-store/ts/exploration/index.ts:28` |
| [`FindingReport`](packages/memory-store/ts/exploration/report-tool.ts.md#interface-FindingReport) | re-export | ×1 | ×5 | from packages/memory-store/ts/exploration/report-tool.ts | `packages/memory-store/ts/exploration/index.ts:30` |
| [`FindingReport`](packages/memory-store/ts/exploration/report-tool.ts.md#interface-FindingReport) | type | ×1 | ×5 |  | `packages/memory-store/ts/exploration/report-tool.ts:20` |
| [`MapEdge`](packages/memory-store/ts/repo_map/visualize/types.ts.md#interface-MapEdge) | interface | ×1 | ×0 |  | `packages/memory-store/ts/repo_map/visualize/types.ts:28-33` |
| [`NewWaveEvent`](packages/agent-factory/src/wave/wave-record.ts.md#interface-NewWaveEvent) | type | ×1 | ×3 | An event to append; `at` defaults to now. | `packages/agent-factory/src/wave/wave-record.ts:280` |
| [`PlanSpecification`](packages/agent-factory/src/answers.ts.md#interface-PlanSpecification) | interface | ×1 | ×1 | One brainstorm specification of the plan, as stored on its record; ids `specification-&lt;n>`. | `packages/agent-factory/src/answers.ts:688-699` |
| [`REPORTED_EXPLORATION`](packages/memory-store/ts/exploration/reported.ts.md#interface-REPORTED_EXPLORATION) | re-export | ×1 | ×2 | from packages/memory-store/ts/exploration/reported.ts | `packages/memory-store/ts/exploration/index.ts:33` |
| [`REPORTED_EXPLORATION`](packages/memory-store/ts/exploration/reported.ts.md#interface-REPORTED_EXPLORATION) | constant | ×1 | ×2 | The name of the exploration that holds a repository's reported findings. | `packages/memory-store/ts/exploration/reported.ts:11` |
| [`ReportSource`](packages/memory-store/ts/exploration/reported.ts.md#interface-ReportSource) | re-export | ×1 | ×2 | from packages/memory-store/ts/exploration/reported.ts | `packages/memory-store/ts/exploration/index.ts:33` |
| [`ReportSource`](packages/memory-store/ts/exploration/reported.ts.md#interface-ReportSource) | interface | ×1 | ×2 | Where a report comes from, set by the program that takes it, never by the agent. | `packages/memory-store/ts/exploration/reported.ts:14-23` |
| [`State`](packages/agent-factory/src/answers.ts.md#interface-State) | type | ×1 | ×1 | `waiting_answer`: the coder asked the supervisor (`factory-question`); the next message answers it. `reviewing`: a task… | `packages/agent-factory/src/answers.ts:29` |
| [`TaskRecord`](packages/agent-factory/src/task/tasks.ts.md#interface-TaskRecord) | interface | ×1 | ×1 |  | `packages/agent-factory/src/task/tasks.ts:28-59` |
| [`Usage`](packages/agent-factory/src/answers.ts.md#interface-Usage) | type | ×1 | ×2 | Tokens and cost (dollars) of model calls; `input` is uncached input tokens. | `packages/agent-factory/src/answers.ts:218` |
| [`WaveReview`](packages/agent-factory/src/answers.ts.md#interface-WaveReview) | type | ×1 | ×1 |  | `packages/agent-factory/src/answers.ts:494-512` |
| [`WaveTaskEntry`](packages/agent-factory/src/wave/wave-record.ts.md#interface-WaveTaskEntry) | type | ×1 | ×1 | A task spec as the `tasks` event stores it, its body (`TaskBody`) flat on it. `key` unique in the wave,… | `packages/agent-factory/src/wave/wave-record.ts:35` |
| [`addFindings`](packages/memory-store/ts/exploration/index.ts.md#interface-addFindings) | function | ×1 | ×1 | Adds `proposals`, all or none, and answers those added. One whose title, category and places of evidence a held finding… | `packages/memory-store/ts/exploration/index.ts:218-238` |
| [`appendPlanEvent`](packages/agent-factory/src/plan/plan-state.ts.md#interface-appendPlanEvent) | function | ×1 | ×1 | Appends one event under the log's lock; the Log steps its kept fold with it. `event` may be a function of the current… | `packages/agent-factory/src/plan/plan-state.ts:75-87` |
| [`appendWaveEvents`](packages/agent-factory/src/wave/wave-store.ts.md#interface-appendWaveEvents) | function | ×1 | ×1 | Appends events to an existing wave in one write under its log's lock. `events` may be a function of the wave's fold… | `packages/agent-factory/src/wave/wave-store.ts:289-304` |
| [`applyExplainerReport`](packages/memory-store/ts/exploration/index.ts.md#interface-applyExplainerReport) | function | ×1 | ×1 | Applies every usable outcome of `report`, an `ExplainerReport`; throws `invalid` for one of another shape. `by` names… | `packages/memory-store/ts/exploration/index.ts:339-353` |
| [`create`](packages/agent-factory/src/base/store.ts.md#interface-create) | function | ×1 | ×1 | Creates `store` when missing and declares `dirs` in it; idempotent. | `packages/agent-factory/src/base/store.ts:41-43` |
| [`createWave`](packages/agent-factory/src/wave/wave-store.ts.md#interface-createWave) | function | ×1 | ×1 | Makes a new wave's home with its log holding its declaration and its index entry, then links it from `wavesDir()`.… | `packages/agent-factory/src/wave/wave-store.ts:261-272` |
| [`factoryHome`](packages/agent-factory/src/base/home.ts.md#interface-factoryHome) | function | ×1 | ×1 | The folder of the factory's machine state, its links followed: a session harness-bridge launched has an agent dir of… | `packages/agent-factory/src/base/home.ts:21-24` |
| [`handLockFile`](packages/agent-factory/src/base/lock.ts.md#interface-handLockFile) | re-export | ×1 | ×1 |  | `packages/agent-factory/src/base/lock.ts:20` |
| [`lockFile`](packages/agent-factory/src/base/lock.ts.md#interface-lockFile) | re-export | ×1 | ×1 |  | `packages/agent-factory/src/base/lock.ts:20` |
| [`openBrainstorm`](packages/agent-factory/src/plan/brainstorm.ts.md#interface-openBrainstorm) | function | ×1 | ×1 | The brainstorm of `repo` (its primary checkout), its store created when missing; with `origin`, each add is stamped as… | `packages/agent-factory/src/plan/brainstorm.ts:500-505` |
| [`recordExplainFailure`](packages/memory-store/ts/exploration/index.ts.md#interface-recordExplainFailure) | function | ×1 | ×1 | Adds one failure to those of `run.ids` that are still open and unexplained; nothing for a clean-up. | `packages/memory-store/ts/exploration/index.ts:356-360` |
| [`registerRepo`](packages/agent-factory/src/base/home.ts.md#interface-registerRepo) | function | ×1 | ×1 | Registers `repo` (a primary checkout): its registration file, empty. | `packages/agent-factory/src/base/home.ts:83-85` |
| [`repoDirName`](packages/agent-factory/src/base/home.ts.md#interface-repoDirName) | function | ×1 | ×1 | Pi's directory name of a path (`/a/b` -> `--a-b--`): one sessions folder per repository, as genai-host names it. | `packages/agent-factory/src/base/home.ts:69-71` |
| [`reportFinding`](packages/memory-store/ts/exploration/index.ts.md#interface-reportFinding) | function | ×1 | ×2 | Stores what an agent noticed in `repository`, or counts it as one more sighting of the finding it repeats. | `packages/memory-store/ts/exploration/index.ts:272-288` |
| [`resolveFindings`](packages/memory-store/ts/exploration/index.ts.md#interface-resolveFindings) | function | ×1 | ×1 | Marks the findings `ids` resolved, all or none; their verdicts stay and an earlier resolution is replaced. Those… | `packages/memory-store/ts/exploration/index.ts:366-388` |
| [`specificationMarkdown`](packages/agent-factory/src/plan/plan-store.ts.md#interface-specificationMarkdown) | function | ×1 | ×1 | What was asked of one specification as markdown, a wave's `goal`: its heading, its own id as `From`, then Today,… | `packages/agent-factory/src/plan/plan-store.ts:124-128` |
| [`startExploration`](packages/memory-store/ts/exploration/index.ts.md#interface-startExploration) | function | ×1 | ×1 | Starts the exploration at the path `exploration` with `start`, an object of the texts `goal`, `yardstick` and… | `packages/memory-store/ts/exploration/index.ts:155-166` |
| [`waveLockPath`](packages/agent-factory/src/base/home.ts.md#interface-waveLockPath) | function | ×1 | ×1 | The wave runner's lock: whoever holds it is the wave's one runner. | `packages/agent-factory/src/base/home.ts:64-66` |
| [`waveLockPath`](packages/agent-factory/src/base/home.ts.md#interface-waveLockPath) | re-export | ×1 | ×1 | from packages/agent-factory/src/base/home.ts | `packages/agent-factory/src/wave/wave-store.ts:54` |
| [`writeTask`](packages/agent-factory/src/task/tasks.ts.md#interface-writeTask) | function | ×1 | ×1 |  | `packages/agent-factory/src/task/tasks.ts:159-161` |

**`FileState`** · `packages/memory-store/ts/repo_map/notes/types.ts:5` · type · ×8 files · ×11 uses

```ts
export type FileState
```

**`MapGraph`** · `packages/memory-store/ts/repo_map/visualize/types.ts:35-45` · interface · ×8 files · ×11 uses

```ts
export interface MapGraph
```

**`NodePage`** · `packages/memory-store/ts/repo_map/visualize/types.ts:56` · type · ×5 files · ×7 uses

```ts
export type NodePage
```

A node's map view at detail "full" without folder IDs: `full` and `interfaces` are present.

**`ExplorerEvent`** · `packages/memory-store/ts/repo_map/visualize/types.ts:98-108` · type · ×4 files · ×5 uses

```ts
export type ExplorerEvent
```

**`SelectionSource`** · `packages/memory-store/ts/repo_map/visualize/types.ts:96` · type · ×4 files · ×3 uses

```ts
export type SelectionSource
```

Who changed the selection; the canvas moves its camera for every source but "canvas".

**`DirectoryPage`** · `packages/memory-store/ts/repo_map/visualize/types.ts:53` · type · ×3 files · ×2 uses

```ts
export type DirectoryPage
```

**`FileInterface`** · `packages/memory-store/ts/repo_map/notes/types.ts:106-130` · interface · ×3 files · ×1 uses

```ts
export interface FileInterface
```

A name a file offers, exported or imported by another file, with its importers.

**`MapNode`** · `packages/memory-store/ts/repo_map/visualize/types.ts:26` · type · ×3 files · ×5 uses

```ts
export type MapNode
```

**`SearchIndex`** · `packages/memory-store/ts/repo_map/visualize/types.ts:66-70` · interface · ×3 files · ×2 uses

```ts
export interface SearchIndex
```

**`FileNode`** · `packages/memory-store/ts/repo_map/visualize/types.ts:16-20` · interface · ×2 files · ×1 uses

```ts
export interface FileNode extends NodeBase
```

**`SearchEntry`** · `packages/memory-store/ts/repo_map/visualize/types.ts:58-64` · interface · ×2 files · ×3 uses

```ts
export interface SearchEntry
```

**`AgentLaunch`** · `packages/agent-factory/src/answers.ts:42-48` · interface · ×1 files · ×2 uses

```ts
export interface AgentLaunch
```

One agent launch as recorded: the tier picked, the model id that tier resolved to then, the thinking level passed.

**`EntryDraft`** · `packages/agent-factory/src/task/state.ts:221` · type · ×1 files · ×1 uses

```ts
export type EntryDraft
```

**`Evidence`** · `packages/memory-store/ts/exploration/index.ts:30` · re-export · ×1 files · ×3 uses

Defined in [`packages/memory-store/ts/exploration/report-tool.ts`](packages/memory-store/ts/exploration/report-tool.ts.md#interface-Evidence)

**`Evidence`** · `packages/memory-store/ts/exploration/report-tool.ts:18` · type · ×1 files · ×3 uses

```ts
export type Evidence
```

**`Explanation`** · `packages/memory-store/ts/exploration/index.ts:24` · re-export · ×1 files · ×2 uses

Defined in [`packages/memory-store/ts/exploration/records.ts`](packages/memory-store/ts/exploration/records.ts.md#interface-Explanation)

**`Explanation`** · `packages/memory-store/ts/exploration/records.ts:31` · type · ×1 files · ×2 uses

```ts
export type Explanation
```

A finding in plain words, for a person who does not know the code.

**`FindingOutcome`** · `packages/memory-store/ts/exploration/explainer.ts:34` · type · ×1 files · ×2 uses

```ts
export type FindingOutcome
```

An optional field that is null is the same as one left out.

**`FindingOutcome`** · `packages/memory-store/ts/exploration/index.ts:28` · re-export · ×1 files · ×2 uses

Defined in [`packages/memory-store/ts/exploration/explainer.ts`](packages/memory-store/ts/exploration/explainer.ts.md#interface-FindingOutcome)

**`FindingReport`** · `packages/memory-store/ts/exploration/index.ts:30` · re-export · ×1 files · ×5 uses

Defined in [`packages/memory-store/ts/exploration/report-tool.ts`](packages/memory-store/ts/exploration/report-tool.ts.md#interface-FindingReport)

**`FindingReport`** · `packages/memory-store/ts/exploration/report-tool.ts:20` · type · ×1 files · ×5 uses

```ts
export type FindingReport
```

**`MapEdge`** · `packages/memory-store/ts/repo_map/visualize/types.ts:28-33` · interface · ×1 files · ×0 uses

```ts
export interface MapEdge
```

**`NewWaveEvent`** · `packages/agent-factory/src/wave/wave-record.ts:280` · type · ×1 files · ×3 uses

```ts
export type NewWaveEvent
```

An event to append; `at` defaults to now.

**`PlanSpecification`** · `packages/agent-factory/src/answers.ts:688-699` · interface · ×1 files · ×1 uses

```ts
export interface PlanSpecification
```

One brainstorm specification of the plan, as stored on its record; ids `specification-<n>`.

**`REPORTED_EXPLORATION`** · `packages/memory-store/ts/exploration/index.ts:33` · re-export · ×1 files · ×2 uses

Defined in [`packages/memory-store/ts/exploration/reported.ts`](packages/memory-store/ts/exploration/reported.ts.md#interface-REPORTED_EXPLORATION)

**`REPORTED_EXPLORATION`** · `packages/memory-store/ts/exploration/reported.ts:11` · constant · ×1 files · ×2 uses

```ts
export const REPORTED_EXPLORATION
```

The name of the exploration that holds a repository's reported findings.

**`ReportSource`** · `packages/memory-store/ts/exploration/index.ts:33` · re-export · ×1 files · ×2 uses

Defined in [`packages/memory-store/ts/exploration/reported.ts`](packages/memory-store/ts/exploration/reported.ts.md#interface-ReportSource)

**`ReportSource`** · `packages/memory-store/ts/exploration/reported.ts:14-23` · interface · ×1 files · ×2 uses

```ts
export interface ReportSource
```

Where a report comes from, set by the program that takes it, never by the agent.

**`State`** · `packages/agent-factory/src/answers.ts:29` · type · ×1 files · ×1 uses

```ts
export type State
```

`waiting_answer`: the coder asked the supervisor (`factory-question`); the next message answers it. `reviewing`: a
task of a wave passed its gates and waits for the wave's reviewer (`review-each.ts`), whose
verdict comes as `/factory reviewed`.

**`TaskRecord`** · `packages/agent-factory/src/task/tasks.ts:28-59` · interface · ×1 files · ×1 uses

```ts
export interface TaskRecord
```

**`Usage`** · `packages/agent-factory/src/answers.ts:218` · type · ×1 files · ×2 uses

```ts
export type Usage
```

Tokens and cost (dollars) of model calls; `input` is uncached input tokens.

**`WaveReview`** · `packages/agent-factory/src/answers.ts:494-512` · type · ×1 files · ×1 uses

```ts
export type WaveReview
```

**`WaveTaskEntry`** · `packages/agent-factory/src/wave/wave-record.ts:35` · type · ×1 files · ×1 uses

```ts
export type WaveTaskEntry
```

A task spec as the `tasks` event stores it, its body (`TaskBody`) flat on it. `key` unique in the wave,
`[A-Za-z0-9._-]+`; `after` = keys of the same wave; `model`: which tier this task's coder runs on, absent: the last
of the wave's `roles.coder`, resolved against the wave's stored settings when the task starts. `id`: the task's id,
given when it is declared and taken by its launch. `review`: the wave's reviewer judges this task before it merges;
absent: only the wave's final review sees its change.

**`addFindings`** · `packages/memory-store/ts/exploration/index.ts:218-238` · function · ×1 files · ×1 uses

```ts
export async function addFindings(
  exploration: string,
  proposals: readonly FindingProposal[],
  by: string,
  options: StoreOptions = {},
): Promise<Finding[]>
```

Adds `proposals`, all or none, and answers those added. One whose title, category and places of evidence a held finding
has already is skipped, unless that one is resolved as fixed or obsolete.

**`appendPlanEvent`** · `packages/agent-factory/src/plan/plan-state.ts:75-87` · function · ×1 files · ×1 uses

```ts
export async function appendPlanEvent(store: string, event: NewPlanEvent | ((state: PlanState | null) => Promise<NewPlanEvent | null>)): Promise<PlanState | null>
```

Appends one event under the log's lock; the Log steps its kept fold with it. `event` may be a function of the
current state (a compare-and-append): null appends nothing. Answers the state after it.

**`appendWaveEvents`** · `packages/agent-factory/src/wave/wave-store.ts:289-304` · function · ×1 files · ×1 uses

```ts
export async function appendWaveEvents(id: string, events: NewWaveEvent[] | ChooseWaveEvents): Promise<WaveEvent[] | null>
```

Appends events to an existing wave in one write under its log's lock. `events` may be a function of the wave's fold
read under that lock (a compare-and-append): it returns the events, or null to append nothing; it may throw. It never
appends to the same wave nor reads it with `readWave`, which may take the lock it runs inside and wait for ever:
`readEvents` answers the wave's events under that lock. Returns the events as written, null when the function returned
null.

**`applyExplainerReport`** · `packages/memory-store/ts/exploration/index.ts:339-353` · function · ×1 files · ×1 uses

```ts
export async function applyExplainerReport(
  run: ExplainerRun,
  report: unknown,
  by: string,
  options: StoreOptions = {},
): Promise<{ missed: UnusedOutcome[]; refused: UnusedOutcome[] }>
```

Applies every usable outcome of `report`, an `ExplainerReport`; throws `invalid` for one of another shape.
`by` names the run: a report applied again under the same name changes nothing, so each run needs a name of its own.

**`create`** · `packages/agent-factory/src/base/store.ts:41-43` · function · ×1 files · ×1 uses

```ts
export async function create(store: string, dirs: readonly string[]): Promise<void>
```

Creates `store` when missing and declares `dirs` in it; idempotent.

**`createWave`** · `packages/agent-factory/src/wave/wave-store.ts:261-272` · function · ×1 files · ×1 uses

```ts
export async function createWave(declaration: WaveDeclaration): Promise<void>
```

Makes a new wave's home with its log holding its declaration and its index entry, then links it from `wavesDir()`. Throws when the wave exists.

**`factoryHome`** · `packages/agent-factory/src/base/home.ts:21-24` · function · ×1 files · ×1 uses

```ts
export function factoryHome(): string
```

The folder of the factory's machine state, its links followed: a session harness-bridge launched has an agent dir of
its own whose `factory` links to the user's, and below that long path a socket exceeds the unix limit.

**`handLockFile`** · `packages/agent-factory/src/base/lock.ts:20` · re-export · ×1 files · ×1 uses

**`lockFile`** · `packages/agent-factory/src/base/lock.ts:20` · re-export · ×1 files · ×1 uses

**`openBrainstorm`** · `packages/agent-factory/src/plan/brainstorm.ts:500-505` · function · ×1 files · ×1 uses

```ts
export async function openBrainstorm(repo: string, origin?: string): Promise<Brainstorm>
```

The brainstorm of `repo` (its primary checkout), its store created when missing; with `origin`, each add is stamped as that session's.

**`recordExplainFailure`** · `packages/memory-store/ts/exploration/index.ts:356-360` · function · ×1 files · ×1 uses

```ts
export async function recordExplainFailure(run: ExplainerRun, reason: string, by: string, options: StoreOptions = {}): Promise<void>
```

Adds one failure to those of `run.ids` that are still open and unexplained; nothing for a clean-up.

**`registerRepo`** · `packages/agent-factory/src/base/home.ts:83-85` · function · ×1 files · ×1 uses

```ts
export async function registerRepo(repo: string): Promise<void>
```

Registers `repo` (a primary checkout): its registration file, empty.

**`repoDirName`** · `packages/agent-factory/src/base/home.ts:69-71` · function · ×1 files · ×1 uses

```ts
export function repoDirName(repo: string): string
```

Pi's directory name of a path (`/a/b` -> `--a-b--`): one sessions folder per repository, as genai-host names it.

**`reportFinding`** · `packages/memory-store/ts/exploration/index.ts:272-288` · function · ×1 files · ×2 uses

```ts
export async function reportFinding(
  repository: string,
  report: FindingReport,
  source: ReportSource,
  options: StoreOptions = {},
): Promise<ReportOutcome>
```

Stores what an agent noticed in `repository`, or counts it as one more sighting of the finding it repeats.

**`resolveFindings`** · `packages/memory-store/ts/exploration/index.ts:366-388` · function · ×1 files · ×1 uses

```ts
export async function resolveFindings(
  exploration: string,
  ids: readonly string[],
  resolution: Resolution,
  by: string,
  { isIncluded = () => true, ...options }: StoreOptions & { isIncluded?: (finding: Finding) => boolean } = {},
): Promise<void>
```

Marks the findings `ids` resolved, all or none; their verdicts stay and an earlier resolution is replaced.
Those `isIncluded` refuses are left as they are.

**`specificationMarkdown`** · `packages/agent-factory/src/plan/plan-store.ts:124-128` · function · ×1 files · ×1 uses

```ts
export function specificationMarkdown(specification: PlanSpecification): string
```

What was asked of one specification as markdown, a wave's `goal`: its heading, its own id as `From`, then Today,
Requirements and Constraints as bullets, each only with entries.
- The approval compares an open wave's goal with this render: any change of it changes every open wave's goal

**`startExploration`** · `packages/memory-store/ts/exploration/index.ts:155-166` · function · ×1 files · ×1 uses

```ts
export async function startExploration(exploration: string, start: unknown, options: StoreOptions = {}): Promise<void>
```

Starts the exploration at the path `exploration` with `start`, an object of the texts `goal`, `yardstick` and `repository`.
Throws `invalid` for a wrong `start` and `refused` when the exploration exists already.

**`waveLockPath`** · `packages/agent-factory/src/base/home.ts:64-66` · function · ×1 files · ×1 uses

```ts
export function waveLockPath(id: string): string
```

The wave runner's lock: whoever holds it is the wave's one runner.

**`waveLockPath`** · `packages/agent-factory/src/wave/wave-store.ts:54` · re-export · ×1 files · ×1 uses

Defined in [`packages/agent-factory/src/base/home.ts`](packages/agent-factory/src/base/home.ts.md#interface-waveLockPath)

**`writeTask`** · `packages/agent-factory/src/task/tasks.ts:159-161` · function · ×1 files · ×1 uses

```ts
export async function writeTask(record: TaskRecord): Promise<void>
```
