# `packages/memory-store/ts`

Stores agents' memory as plain files; repository map, user memory, changelog and exploration findings build on it.

Agents and commands share these files without a server, so the library itself has to keep concurrent writes apart and refuse unsafe paths. It has a general core and four plugins: the repository map, which describes what each file and directory of a repository is for; the user memory, which holds lasting facts about the user; the changelog, which records what each landing on a repository's default branch changed; and the exploration, which collects the problems agents find in a repository and what became of them.

In the core, `store/` keeps memories as files that are changed in place, while `log/` keeps histories that edits append to and from which the current state is replayed. Edits to both run under the file locks of `lock.ts`, which take over a lock left by a crashed process; reading a store takes no lock. `slot-pool.ts` builds on the same locks a queue for a limited number of slots, which the agent factory imports for its work folders and the package `merge-queue` for its merge queues. The plugins reach the core through `plugin-kit.ts` and all four keep their records in logs. Through the same door the repository map and the exploration read what an agent answered by a shared contract (`agent-answers.ts`): the typed value the factory passes on, else a JSON block of its report. The command in `cli/` works on the store and hands calls of `exploration` over to that plugin. `render/` prints path trees for the repository map and the user memory, and keeps a folder of generated pages in line with their source.

## Boundaries

- The plugins' source imports the core only through `plugin-kit.ts`; a test fails on a relative import around it, but does not check the plugins' own test files
- The main entry exports nothing of the plugins; each of the four has a package entry of its own
- File locks rely on Linux `/proc`, so they work on Linux only

## Where to change

- Offer something new to packages that import `memory-store`: `packages/memory-store/ts/index.ts`
- Let a plugin use another part of the core: `packages/memory-store/ts/plugin-kit.ts`
- Fix writers that block each other or a lock that is never released: `packages/memory-store/ts/lock.ts`
- Change the queue order or how waiting works for work folders and merges: `packages/memory-store/ts/slot-pool.ts`
- Add a failure code callers can react to: `packages/memory-store/ts/util.ts`

## Parent

- [`packages/memory-store/`](../memory-store.md)

## Contents

| Name                                         | Description |
| -------------------------------------------- | --- |
| [`changelog/`](ts/changelog.md)              | Changelog library: records what landed on a repository's default branch, as a log and as a markdown file. |
| [`cli/`](ts/cli.md)                          | The `memory-store` command line tool, with which agents create, list, read and change their file-based memory. |
| [`exploration/`](ts/exploration.md)          | Lets many agents record, check and explain problems they find in a repository, and shows them as a report or a panel. |
| [`log/`](ts/log.md)                          | Append-only logs for data several agents edit: keeps who changed what and why, and replays the current state. |
| [`render/`](ts/render.md)                    | Shared helpers for generated documentation: print a tree of paths as text and keep a folder of pages in sync. |
| [`repo_map/`](ts/repo_map.md)                | The repository map: describes what each file and directory of a repository is for, as a library, command and viewer. |
| [`store/`](ts/store.md)                      | Library that keeps agents' memories as files on disk: finds, checks, reads and changes them safely. |
| [`user_memory/`](ts/user_memory.md)          | Long-term memory about the user: a tree of topics with lasting facts that agents read and edit through tools. |
| [`agent-answers.ts`](ts/agent-answers.ts.md) | Reads an agent's answer against its contract and words the request for agents that answer in a JSON block. |
| [`index.ts`](ts/index.ts.md)                 | Public entry of the memory-store library: memory stores, logs, rendering, page sync and file locks. |
| [`lock.ts`](ts/lock.ts.md)                   | File locks that let only one process at a time write to a memory store or log. |
| [`plugin-kit.ts`](ts/plugin-kit.ts.md)       | The only door through which the repository map, user memory, changelog and exploration may use the memory-store core. |
| [`slot-pool.ts`](ts/slot-pool.ts.md)         | A queue through which processes share a limited number of slots, coordinated by files in one folder. |
| [`util.ts`](ts/util.ts.md)                   | Shared basics of the memory-store library: its error type, value and error checks, JSON lines and safe file writes. |

## Entry points

- [`packages/memory-store/ts/index.ts`](ts/index.ts.md) — The memory-store library, imported as `memory-store`

## Imports from

- [`src/frontend/lib/repo-map/`](../../src/frontend/lib/repo-map.md)

## Imported by

- [`factory/`](../../factory.md)
- [`src/frontend/lib/repo-map/`](../../src/frontend/lib/repo-map.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FileState`](ts/repo_map/notes/types.ts.md#interface-FileState) | type | ×8 | ×11 |  | `packages/memory-store/ts/repo_map/notes/types.ts:5` |
| [`MapGraph`](ts/repo_map/visualize/types.ts.md#interface-MapGraph) | interface | ×8 | ×11 |  | `packages/memory-store/ts/repo_map/visualize/types.ts:35-45` |
| [`NodePage`](ts/repo_map/visualize/types.ts.md#interface-NodePage) | type | ×5 | ×7 | A node's map view at detail "full" without folder IDs: `full` and `interfaces` are present. | `packages/memory-store/ts/repo_map/visualize/types.ts:56` |
| [`ExplorerEvent`](ts/repo_map/visualize/types.ts.md#interface-ExplorerEvent) | type | ×4 | ×5 |  | `packages/memory-store/ts/repo_map/visualize/types.ts:98-108` |
| [`SelectionSource`](ts/repo_map/visualize/types.ts.md#interface-SelectionSource) | type | ×4 | ×3 | Who changed the selection; the canvas moves its camera for every source but "canvas". | `packages/memory-store/ts/repo_map/visualize/types.ts:96` |
| [`DirectoryPage`](ts/repo_map/visualize/types.ts.md#interface-DirectoryPage) | type | ×3 | ×2 |  | `packages/memory-store/ts/repo_map/visualize/types.ts:53` |
| [`FileInterface`](ts/repo_map/notes/types.ts.md#interface-FileInterface) | interface | ×3 | ×1 | A name a file offers, exported or imported by another file, with its importers. | `packages/memory-store/ts/repo_map/notes/types.ts:106-130` |
| [`MapNode`](ts/repo_map/visualize/types.ts.md#interface-MapNode) | type | ×3 | ×5 |  | `packages/memory-store/ts/repo_map/visualize/types.ts:26` |
| [`SearchIndex`](ts/repo_map/visualize/types.ts.md#interface-SearchIndex) | interface | ×3 | ×2 |  | `packages/memory-store/ts/repo_map/visualize/types.ts:66-70` |
| [`FileNode`](ts/repo_map/visualize/types.ts.md#interface-FileNode) | interface | ×2 | ×1 |  | `packages/memory-store/ts/repo_map/visualize/types.ts:16-20` |
| [`SearchEntry`](ts/repo_map/visualize/types.ts.md#interface-SearchEntry) | interface | ×2 | ×3 |  | `packages/memory-store/ts/repo_map/visualize/types.ts:58-64` |
| [`Evidence`](ts/exploration/report-tool.ts.md#interface-Evidence) | re-export | ×1 | ×3 | from packages/memory-store/ts/exploration/report-tool.ts | `packages/memory-store/ts/exploration/index.ts:30` |
| [`Evidence`](ts/exploration/report-tool.ts.md#interface-Evidence) | type | ×1 | ×3 |  | `packages/memory-store/ts/exploration/report-tool.ts:18` |
| [`Explanation`](ts/exploration/records.ts.md#interface-Explanation) | re-export | ×1 | ×2 | from packages/memory-store/ts/exploration/records.ts | `packages/memory-store/ts/exploration/index.ts:24` |
| [`Explanation`](ts/exploration/records.ts.md#interface-Explanation) | type | ×1 | ×2 | A finding in plain words, for a person who does not know the code. | `packages/memory-store/ts/exploration/records.ts:31` |
| [`FindingOutcome`](ts/exploration/explainer.ts.md#interface-FindingOutcome) | type | ×1 | ×2 | An optional field that is null is the same as one left out. | `packages/memory-store/ts/exploration/explainer.ts:34` |
| [`FindingOutcome`](ts/exploration/explainer.ts.md#interface-FindingOutcome) | re-export | ×1 | ×2 | from packages/memory-store/ts/exploration/explainer.ts | `packages/memory-store/ts/exploration/index.ts:28` |
| [`FindingReport`](ts/exploration/report-tool.ts.md#interface-FindingReport) | re-export | ×1 | ×5 | from packages/memory-store/ts/exploration/report-tool.ts | `packages/memory-store/ts/exploration/index.ts:30` |
| [`FindingReport`](ts/exploration/report-tool.ts.md#interface-FindingReport) | type | ×1 | ×5 |  | `packages/memory-store/ts/exploration/report-tool.ts:20` |
| [`MapEdge`](ts/repo_map/visualize/types.ts.md#interface-MapEdge) | interface | ×1 | ×0 |  | `packages/memory-store/ts/repo_map/visualize/types.ts:28-33` |
| [`REPORTED_EXPLORATION`](ts/exploration/reported.ts.md#interface-REPORTED_EXPLORATION) | re-export | ×1 | ×2 | from packages/memory-store/ts/exploration/reported.ts | `packages/memory-store/ts/exploration/index.ts:33` |
| [`REPORTED_EXPLORATION`](ts/exploration/reported.ts.md#interface-REPORTED_EXPLORATION) | constant | ×1 | ×2 | The name of the exploration that holds a repository's reported findings. | `packages/memory-store/ts/exploration/reported.ts:11` |
| [`ReportSource`](ts/exploration/reported.ts.md#interface-ReportSource) | re-export | ×1 | ×2 | from packages/memory-store/ts/exploration/reported.ts | `packages/memory-store/ts/exploration/index.ts:33` |
| [`ReportSource`](ts/exploration/reported.ts.md#interface-ReportSource) | interface | ×1 | ×2 | Where a report comes from, set by the program that takes it, never by the agent. | `packages/memory-store/ts/exploration/reported.ts:14-23` |
| [`addFindings`](ts/exploration/index.ts.md#interface-addFindings) | function | ×1 | ×1 | Adds `proposals`, all or none, and answers those added. One whose title, category and places of evidence a held finding… | `packages/memory-store/ts/exploration/index.ts:218-238` |
| [`applyExplainerReport`](ts/exploration/index.ts.md#interface-applyExplainerReport) | function | ×1 | ×1 | Applies every usable outcome of `report`, an `ExplainerReport`; throws `invalid` for one of another shape. `by` names… | `packages/memory-store/ts/exploration/index.ts:339-353` |
| [`recordExplainFailure`](ts/exploration/index.ts.md#interface-recordExplainFailure) | function | ×1 | ×1 | Adds one failure to those of `run.ids` that are still open and unexplained; nothing for a clean-up. | `packages/memory-store/ts/exploration/index.ts:356-360` |
| [`reportFinding`](ts/exploration/index.ts.md#interface-reportFinding) | function | ×1 | ×2 | Stores what an agent noticed in `repository`, or counts it as one more sighting of the finding it repeats. | `packages/memory-store/ts/exploration/index.ts:272-288` |
| [`resolveFindings`](ts/exploration/index.ts.md#interface-resolveFindings) | function | ×1 | ×1 | Marks the findings `ids` resolved, all or none; their verdicts stay and an earlier resolution is replaced. Those… | `packages/memory-store/ts/exploration/index.ts:366-388` |
| [`startExploration`](ts/exploration/index.ts.md#interface-startExploration) | function | ×1 | ×1 | Starts the exploration at the path `exploration` with `start`, an object of the texts `goal`, `yardstick` and… | `packages/memory-store/ts/exploration/index.ts:155-166` |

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

**`Evidence`** · `packages/memory-store/ts/exploration/index.ts:30` · re-export · ×1 files · ×3 uses

Defined in [`packages/memory-store/ts/exploration/report-tool.ts`](ts/exploration/report-tool.ts.md#interface-Evidence)

**`Evidence`** · `packages/memory-store/ts/exploration/report-tool.ts:18` · type · ×1 files · ×3 uses

```ts
export type Evidence
```

**`Explanation`** · `packages/memory-store/ts/exploration/index.ts:24` · re-export · ×1 files · ×2 uses

Defined in [`packages/memory-store/ts/exploration/records.ts`](ts/exploration/records.ts.md#interface-Explanation)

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

Defined in [`packages/memory-store/ts/exploration/explainer.ts`](ts/exploration/explainer.ts.md#interface-FindingOutcome)

**`FindingReport`** · `packages/memory-store/ts/exploration/index.ts:30` · re-export · ×1 files · ×5 uses

Defined in [`packages/memory-store/ts/exploration/report-tool.ts`](ts/exploration/report-tool.ts.md#interface-FindingReport)

**`FindingReport`** · `packages/memory-store/ts/exploration/report-tool.ts:20` · type · ×1 files · ×5 uses

```ts
export type FindingReport
```

**`MapEdge`** · `packages/memory-store/ts/repo_map/visualize/types.ts:28-33` · interface · ×1 files · ×0 uses

```ts
export interface MapEdge
```

**`REPORTED_EXPLORATION`** · `packages/memory-store/ts/exploration/index.ts:33` · re-export · ×1 files · ×2 uses

Defined in [`packages/memory-store/ts/exploration/reported.ts`](ts/exploration/reported.ts.md#interface-REPORTED_EXPLORATION)

**`REPORTED_EXPLORATION`** · `packages/memory-store/ts/exploration/reported.ts:11` · constant · ×1 files · ×2 uses

```ts
export const REPORTED_EXPLORATION
```

The name of the exploration that holds a repository's reported findings.

**`ReportSource`** · `packages/memory-store/ts/exploration/index.ts:33` · re-export · ×1 files · ×2 uses

Defined in [`packages/memory-store/ts/exploration/reported.ts`](ts/exploration/reported.ts.md#interface-ReportSource)

**`ReportSource`** · `packages/memory-store/ts/exploration/reported.ts:14-23` · interface · ×1 files · ×2 uses

```ts
export interface ReportSource
```

Where a report comes from, set by the program that takes it, never by the agent.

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

**`recordExplainFailure`** · `packages/memory-store/ts/exploration/index.ts:356-360` · function · ×1 files · ×1 uses

```ts
export async function recordExplainFailure(run: ExplainerRun, reason: string, by: string, options: StoreOptions = {}): Promise<void>
```

Adds one failure to those of `run.ids` that are still open and unexplained; nothing for a clean-up.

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

**`startExploration`** · `packages/memory-store/ts/exploration/index.ts:155-166` · function · ×1 files · ×1 uses

```ts
export async function startExploration(exploration: string, start: unknown, options: StoreOptions = {}): Promise<void>
```

Starts the exploration at the path `exploration` with `start`, an object of the texts `goal`, `yardstick` and `repository`.
Throws `invalid` for a wrong `start` and `refused` when the exploration exists already.
