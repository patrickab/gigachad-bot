# `packages/memory-store`

Package for what agents remember: file-based memory, repository map, memory about the user, exploration findings.

Agents and programs keep lasting knowledge here as plain files that they share without a server. Four things build on this file store: the repository map, which describes what each file and directory of a repository is for; the user memory, which holds lasting facts about the user; the changelog, which records what each landing the agent factory makes on a repository's default branch changed; and the exploration, which collects the problems agents find in a repository and what became of them, and renders a report. The library also offers the queue for a limited number of slots on which the factory's work folders and the package `merge-queue` are built.

Agents work through the commands `memory-store` and `repo-map` or through tools a program offers them, programs through the library in `ts/`. All of them change the same files, so the library itself keeps concurrent writes apart with file locks and takes over a lock that a crashed process left. `repo-map` can also serve the repository map as a web page. The Linux desktop app in `apps/` puts a native window around that page, asks for the server's address and guards which pages the window may show.

## Boundaries

- Other packages can import only its six library entries: the store, the user memory, the changelog, the exploration, the repository map and the slot queue
- The commands and the library run under Bun straight from their TypeScript sources, without a build step: the map viewer bundles its browser code in memory when it runs, and only the desktop app is built beforehand

## Where to change

- Change how memory files are stored, locked or checked: `packages/memory-store/ts/lock.ts`, `packages/memory-store/ts/store`
- Change the repository map, its command or its web viewer: `packages/memory-store/ts/repo_map`
- Change what agents remember about the user and how they edit it: `packages/memory-store/ts/user_memory`
- Change how agents record and explain findings about a repository: `packages/memory-store/ts/exploration`
- Offer another command or library entry to other packages: `packages/memory-store/README.md`, `packages/memory-store/package.json`

## Parent

- [`packages/`](../packages.md)

## Contents

| Name                                             | Description |
| ------------------------------------------------ | --- |
| [`apps/`](memory-store/apps.md)                  | Holds the desktop application of the memory-store package: a Linux window for browsing repository maps. |
| [`ts/`](memory-store/ts.md)                      | Stores agents' memory as plain files; repository map, user memory, changelog and exploration findings build on it. |
| [`.gitignore`](memory-store/.gitignore.md)       | Keeps run output and installed dependencies of the memory-store package out of git. |
| [`README.md`](memory-store/README.md.md)         | Guide to memory-store, the file-based memory for agents: terms, command line, library and the plugins built on it. |
| [`bunfig.toml`](memory-store/bunfig.toml.md)     | Makes the memory-store package's `bun test` runs use a temp folder of their own, removed with the run. |
| [`package.json`](memory-store/package.json.md)   | Package manifest of memory-store: its two commands, seven library entries, scripts and dependencies. |
| [`tsconfig.json`](memory-store/tsconfig.json.md) | Type-check settings for memory-store and the web page of its explorer app. |

## Imports from

- [`src/frontend/lib/`](../src/frontend/lib.md)
- [`src/frontend/lib/repo-map/`](../src/frontend/lib/repo-map.md)

## Imported by

- [`factory/`](../factory.md)
- [`src/frontend/lib/repo-map/`](../src/frontend/lib/repo-map.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FileState`](memory-store/ts/repo_map/notes/types.ts.md#interface-FileState) | type | ×8 | ×11 |  | `packages/memory-store/ts/repo_map/notes/types.ts:5` |
| [`MapGraph`](memory-store/ts/repo_map/visualize/types.ts.md#interface-MapGraph) | interface | ×8 | ×11 |  | `packages/memory-store/ts/repo_map/visualize/types.ts:35-45` |
| [`NodePage`](memory-store/ts/repo_map/visualize/types.ts.md#interface-NodePage) | type | ×5 | ×7 | A node's map view at detail "full" without folder IDs: `full` and `interfaces` are present. | `packages/memory-store/ts/repo_map/visualize/types.ts:56` |
| [`ExplorerEvent`](memory-store/ts/repo_map/visualize/types.ts.md#interface-ExplorerEvent) | type | ×4 | ×5 |  | `packages/memory-store/ts/repo_map/visualize/types.ts:98-108` |
| [`SelectionSource`](memory-store/ts/repo_map/visualize/types.ts.md#interface-SelectionSource) | type | ×4 | ×3 | Who changed the selection; the canvas moves its camera for every source but "canvas". | `packages/memory-store/ts/repo_map/visualize/types.ts:96` |
| [`DirectoryPage`](memory-store/ts/repo_map/visualize/types.ts.md#interface-DirectoryPage) | type | ×3 | ×2 |  | `packages/memory-store/ts/repo_map/visualize/types.ts:53` |
| [`FileInterface`](memory-store/ts/repo_map/notes/types.ts.md#interface-FileInterface) | interface | ×3 | ×1 | A name a file offers, exported or imported by another file, with its importers. | `packages/memory-store/ts/repo_map/notes/types.ts:106-130` |
| [`MapNode`](memory-store/ts/repo_map/visualize/types.ts.md#interface-MapNode) | type | ×3 | ×5 |  | `packages/memory-store/ts/repo_map/visualize/types.ts:26` |
| [`SearchIndex`](memory-store/ts/repo_map/visualize/types.ts.md#interface-SearchIndex) | interface | ×3 | ×2 |  | `packages/memory-store/ts/repo_map/visualize/types.ts:66-70` |
| [`FileNode`](memory-store/ts/repo_map/visualize/types.ts.md#interface-FileNode) | interface | ×2 | ×1 |  | `packages/memory-store/ts/repo_map/visualize/types.ts:16-20` |
| [`SearchEntry`](memory-store/ts/repo_map/visualize/types.ts.md#interface-SearchEntry) | interface | ×2 | ×3 |  | `packages/memory-store/ts/repo_map/visualize/types.ts:58-64` |
| [`Evidence`](memory-store/ts/exploration/report-tool.ts.md#interface-Evidence) | re-export | ×1 | ×3 | from packages/memory-store/ts/exploration/report-tool.ts | `packages/memory-store/ts/exploration/index.ts:30` |
| [`Evidence`](memory-store/ts/exploration/report-tool.ts.md#interface-Evidence) | type | ×1 | ×3 |  | `packages/memory-store/ts/exploration/report-tool.ts:18` |
| [`Explanation`](memory-store/ts/exploration/records.ts.md#interface-Explanation) | re-export | ×1 | ×2 | from packages/memory-store/ts/exploration/records.ts | `packages/memory-store/ts/exploration/index.ts:24` |
| [`Explanation`](memory-store/ts/exploration/records.ts.md#interface-Explanation) | type | ×1 | ×2 | A finding in plain words, for a person who does not know the code. | `packages/memory-store/ts/exploration/records.ts:31` |
| [`FindingOutcome`](memory-store/ts/exploration/explainer.ts.md#interface-FindingOutcome) | type | ×1 | ×2 | An optional field that is null is the same as one left out. | `packages/memory-store/ts/exploration/explainer.ts:34` |
| [`FindingOutcome`](memory-store/ts/exploration/explainer.ts.md#interface-FindingOutcome) | re-export | ×1 | ×2 | from packages/memory-store/ts/exploration/explainer.ts | `packages/memory-store/ts/exploration/index.ts:28` |
| [`FindingReport`](memory-store/ts/exploration/report-tool.ts.md#interface-FindingReport) | re-export | ×1 | ×5 | from packages/memory-store/ts/exploration/report-tool.ts | `packages/memory-store/ts/exploration/index.ts:30` |
| [`FindingReport`](memory-store/ts/exploration/report-tool.ts.md#interface-FindingReport) | type | ×1 | ×5 |  | `packages/memory-store/ts/exploration/report-tool.ts:20` |
| [`MapEdge`](memory-store/ts/repo_map/visualize/types.ts.md#interface-MapEdge) | interface | ×1 | ×0 |  | `packages/memory-store/ts/repo_map/visualize/types.ts:28-33` |
| [`REPORTED_EXPLORATION`](memory-store/ts/exploration/reported.ts.md#interface-REPORTED_EXPLORATION) | re-export | ×1 | ×2 | from packages/memory-store/ts/exploration/reported.ts | `packages/memory-store/ts/exploration/index.ts:33` |
| [`REPORTED_EXPLORATION`](memory-store/ts/exploration/reported.ts.md#interface-REPORTED_EXPLORATION) | constant | ×1 | ×2 | The name of the exploration that holds a repository's reported findings. | `packages/memory-store/ts/exploration/reported.ts:11` |
| [`ReportSource`](memory-store/ts/exploration/reported.ts.md#interface-ReportSource) | re-export | ×1 | ×2 | from packages/memory-store/ts/exploration/reported.ts | `packages/memory-store/ts/exploration/index.ts:33` |
| [`ReportSource`](memory-store/ts/exploration/reported.ts.md#interface-ReportSource) | interface | ×1 | ×2 | Where a report comes from, set by the program that takes it, never by the agent. | `packages/memory-store/ts/exploration/reported.ts:14-23` |
| [`addFindings`](memory-store/ts/exploration/index.ts.md#interface-addFindings) | function | ×1 | ×1 | Adds `proposals`, all or none, and answers those added. One whose title, category and places of evidence a held finding… | `packages/memory-store/ts/exploration/index.ts:218-238` |
| [`applyExplainerReport`](memory-store/ts/exploration/index.ts.md#interface-applyExplainerReport) | function | ×1 | ×1 | Applies every usable outcome of `report`, an `ExplainerReport`; throws `invalid` for one of another shape. `by` names… | `packages/memory-store/ts/exploration/index.ts:339-353` |
| [`recordExplainFailure`](memory-store/ts/exploration/index.ts.md#interface-recordExplainFailure) | function | ×1 | ×1 | Adds one failure to those of `run.ids` that are still open and unexplained; nothing for a clean-up. | `packages/memory-store/ts/exploration/index.ts:356-360` |
| [`reportFinding`](memory-store/ts/exploration/index.ts.md#interface-reportFinding) | function | ×1 | ×2 | Stores what an agent noticed in `repository`, or counts it as one more sighting of the finding it repeats. | `packages/memory-store/ts/exploration/index.ts:272-288` |
| [`resolveFindings`](memory-store/ts/exploration/index.ts.md#interface-resolveFindings) | function | ×1 | ×1 | Marks the findings `ids` resolved, all or none; their verdicts stay and an earlier resolution is replaced. Those… | `packages/memory-store/ts/exploration/index.ts:366-388` |
| [`startExploration`](memory-store/ts/exploration/index.ts.md#interface-startExploration) | function | ×1 | ×1 | Starts the exploration at the path `exploration` with `start`, an object of the texts `goal`, `yardstick` and… | `packages/memory-store/ts/exploration/index.ts:155-166` |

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

Defined in [`packages/memory-store/ts/exploration/report-tool.ts`](memory-store/ts/exploration/report-tool.ts.md#interface-Evidence)

**`Evidence`** · `packages/memory-store/ts/exploration/report-tool.ts:18` · type · ×1 files · ×3 uses

```ts
export type Evidence
```

**`Explanation`** · `packages/memory-store/ts/exploration/index.ts:24` · re-export · ×1 files · ×2 uses

Defined in [`packages/memory-store/ts/exploration/records.ts`](memory-store/ts/exploration/records.ts.md#interface-Explanation)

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

Defined in [`packages/memory-store/ts/exploration/explainer.ts`](memory-store/ts/exploration/explainer.ts.md#interface-FindingOutcome)

**`FindingReport`** · `packages/memory-store/ts/exploration/index.ts:30` · re-export · ×1 files · ×5 uses

Defined in [`packages/memory-store/ts/exploration/report-tool.ts`](memory-store/ts/exploration/report-tool.ts.md#interface-FindingReport)

**`FindingReport`** · `packages/memory-store/ts/exploration/report-tool.ts:20` · type · ×1 files · ×5 uses

```ts
export type FindingReport
```

**`MapEdge`** · `packages/memory-store/ts/repo_map/visualize/types.ts:28-33` · interface · ×1 files · ×0 uses

```ts
export interface MapEdge
```

**`REPORTED_EXPLORATION`** · `packages/memory-store/ts/exploration/index.ts:33` · re-export · ×1 files · ×2 uses

Defined in [`packages/memory-store/ts/exploration/reported.ts`](memory-store/ts/exploration/reported.ts.md#interface-REPORTED_EXPLORATION)

**`REPORTED_EXPLORATION`** · `packages/memory-store/ts/exploration/reported.ts:11` · constant · ×1 files · ×2 uses

```ts
export const REPORTED_EXPLORATION
```

The name of the exploration that holds a repository's reported findings.

**`ReportSource`** · `packages/memory-store/ts/exploration/index.ts:33` · re-export · ×1 files · ×2 uses

Defined in [`packages/memory-store/ts/exploration/reported.ts`](memory-store/ts/exploration/reported.ts.md#interface-ReportSource)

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
