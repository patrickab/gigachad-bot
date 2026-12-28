# `packages/memory-store/ts/repo_map/scouting`

The shared kit for giving work to scouts, the read-only agents that write, check and explore a repository's map.

Several passes of `repo-map populate` hand parts of a repository to scouts, which the agent factory starts on request: writing notes and overviews, checking them, and exploring the code. What these passes do alike lives here, so that each one adds only what its scouts are asked and how their work is judged.

A pass measures its files with Repomix and splits them into groups near a token target; directories are sized and grouped by the text shown for them. The source or text of a group is written as part files that each fit one read of an agent, outside the repository. The scout engine then starts one scout per group, waits for it, asks the pass which paths are still missed, and gives those one retry unless the scout may still run. A failed scout does not stop the others. Passes whose scouts answer with data read it from the JSON block at the end of the report; a fault in the block is an error that names its place. The checking and exploring passes also log their scouts in the map's store through `job-log.ts`, where an entry stays open until its result is stored, so that a later run can collect it.

## Boundaries

- Imports nothing from `populate`, `checks` or `explore`, which all build on it
- The job log holds the mechanics only: record types, file names and refusal messages belong to `checks` and `explore`

## Where to change

- Change how many scouts run at once, how long one may take or how failures are retried: `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts`
- Change what a scout is shown of a directory: `packages/memory-store/ts/repo_map/scouting/directory-views.ts`
- Change the form in which scouts must report data: `packages/memory-store/ts/repo_map/scouting/report-block.ts`

## Parent

- [`packages/memory-store/ts/repo_map/`](../repo_map.md)

## Contents

| Name                                                   | Description |
| ------------------------------------------------------ | --- |
| [`directory-views.ts`](scouting/directory-views.ts.md) | Prepares what a scout that writes or checks overviews is shown of each directory, and groups directories by size. |
| [`job-log.ts`](scouting/job-log.ts.md)                 | The append-only log of agent jobs in a map's store, each open until its result is filled in. |
| [`measure.ts`](scouting/measure.ts.md)                 | Measures how many tokens each file takes, to group files for scouts, and applies a run's path scope. |
| [`pack.ts`](scouting/pack.ts.md)                       | Writes the files a scout (read-only agent) is to read as parts small enough for one read each. |
| [`report-block.ts`](scouting/report-block.ts.md)       | Reads the JSON block a map scout ends its report with and checks the values in it. |
| [`report-lines.ts`](scouting/report-lines.ts.md)       | The lines the scouting passes word alike in a dry run's listing and in a run's report. |
| [`scout-rounds.ts`](scouting/scout-rounds.ts.md)       | Starts the factory's scouts for a pass, waits for them, checks what each did and retries missed work once. |
| [`split.ts`](scouting/split.ts.md)                     | Splits measured files into scout groups near a token target, keeping files of a directory together. |
| [`types.ts`](scouting/types.ts.md)                     | Types of the measured files, their groups and packs, and the run of a scout. |

## Imports from

- [`packages/memory-store/ts/`](../../ts.md)
- [`packages/memory-store/ts/repo_map/`](../repo_map.md)
- [`packages/memory-store/ts/repo_map/notes/`](notes.md)

## Imported by

- [`packages/memory-store/ts/repo_map/checks/`](checks.md)
- [`packages/memory-store/ts/repo_map/explore/`](explore.md)
- [`packages/memory-store/ts/repo_map/populate/`](populate.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ScoutRun`](scouting/types.ts.md#interface-ScoutRun) | interface | ×10 | ×19 |  | `packages/memory-store/ts/repo_map/scouting/types.ts:39-49` |
| [`isInScope`](scouting/measure.ts.md#interface-isInScope) | function | ×6 | ×8 | Whether `path` is one of `scope` or lies below one; an empty scope holds everything. | `packages/memory-store/ts/repo_map/scouting/measure.ts:18-20` |
| [`Group`](scouting/types.ts.md#interface-Group) | interface | ×4 | ×7 |  | `packages/memory-store/ts/repo_map/scouting/types.ts:19-28` |
| [`ScoutPass`](scouting/scout-rounds.ts.md#interface-ScoutPass) | interface | ×4 | ×4 | What a pass supplies to run its scouts. | `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts:22-31` |
| [`effortLines`](scouting/report-lines.ts.md#interface-effortLines) | function | ×4 | ×4 |  | `packages/memory-store/ts/repo_map/scouting/report-lines.ts:27-33` |
| [`pathListLines`](scouting/report-lines.ts.md#interface-pathListLines) | function | ×4 | ×24 |  | `packages/memory-store/ts/repo_map/scouting/report-lines.ts:8-11` |
| [`runScoutJobs`](scouting/scout-rounds.ts.md#interface-runScoutJobs) | function | ×4 | ×4 | One scout per job; a job with missed paths whose scout has ended gets one retry for those paths. A failed scout does… | `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts:98-117` |
| [`scoutFailureLines`](scouting/report-lines.ts.md#interface-scoutFailureLines) | function | ×4 | ×5 |  | `packages/memory-store/ts/repo_map/scouting/report-lines.ts:39-41` |
| [`MAX_CONCURRENT_SCOUTS`](scouting/scout-rounds.ts.md#interface-MAX_CONCURRENT_SCOUTS) | constant | ×3 | ×2 | A scout queued inside the factory would use up its time limit before it ran | `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts:8` |
| [`REPORT_SHAPE_RULES`](scouting/report-block.ts.md#interface-REPORT_SHAPE_RULES) | constant | ×3 | ×4 | Task lines that ask for a report `lastJsonBlock` reads; the form of the block follows them. | `packages/memory-store/ts/repo_map/scouting/report-block.ts:9-14` |
| [`ScoutRequest`](scouting/scout-rounds.ts.md#interface-ScoutRequest) | type | ×3 | ×3 | What one scout is asked for; `length` is that of its report, default "brief". | `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts:17-19` |
| [`SizedFile`](scouting/types.ts.md#interface-SizedFile) | interface | ×3 | ×4 |  | `packages/memory-store/ts/repo_map/scouting/types.ts:3-8` |
| [`findingCountLine`](scouting/report-lines.ts.md#interface-findingCountLine) | function | ×3 | ×3 | `findingCount` leaves out findings that were already recorded. | `packages/memory-store/ts/repo_map/scouting/report-lines.ts:23-25` |
| [`lastJsonBlock`](scouting/report-block.ts.md#interface-lastJsonBlock) | function | ×3 | ×3 | Parses the last fenced `json` block, since a scout may show other blocks before it. | `packages/memory-store/ts/repo_map/scouting/report-block.ts:17-24` |
| [`leftOverText`](scouting/report-lines.ts.md#interface-leftOverText) | function | ×3 | ×3 |  | `packages/memory-store/ts/repo_map/scouting/report-lines.ts:18-20` |
| [`listAt`](scouting/report-block.ts.md#interface-listAt) | function | ×3 | ×8 |  | `packages/memory-store/ts/repo_map/scouting/report-block.ts:40-43` |
| [`objectAt`](scouting/report-block.ts.md#interface-objectAt) | function | ×3 | ×9 |  | `packages/memory-store/ts/repo_map/scouting/report-block.ts:34-38` |
| [`plannedGroupLines`](scouting/report-lines.ts.md#interface-plannedGroupLines) | function | ×3 | ×3 |  | `packages/memory-store/ts/repo_map/scouting/report-lines.ts:13-16` |
| [`splitIntoGroups`](scouting/split.ts.md#interface-splitIntoGroups) | function | ×3 | ×3 | Every file lands in one group; groups and files follow the tree (own files before subdirectories, names by code unit),… | `packages/memory-store/ts/repo_map/scouting/split.ts:29-42` |
| [`writeParts`](scouting/pack.ts.md#interface-writeParts) | function | ×3 | ×4 | Writes `text` as `&lt;name>-001.txt`, ... into the existing `directory` and returns the paths in reading order. | `packages/memory-store/ts/repo_map/scouting/pack.ts:40-45` |
| [`JobLog`](scouting/job-log.ts.md#interface-JobLog) | class | ×2 | ×2 |  | `packages/memory-store/ts/repo_map/scouting/job-log.ts:17-49` |
| [`ScoutJob`](scouting/scout-rounds.ts.md#interface-ScoutJob) | interface | ×2 | ×2 |  | `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts:33-38` |
| [`awaitScout`](scouting/scout-rounds.ts.md#interface-awaitScout) | function | ×2 | ×2 | Waits for a scout started earlier, at most SCOUT_TIME_LIMIT_MS from now. | `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts:120-122` |
| [`depthOf`](scouting/directory-views.ts.md#interface-depthOf) | function | ×2 | ×5 |  | `packages/memory-store/ts/repo_map/scouting/directory-views.ts:17-19` |
| [`estimatedTokens`](scouting/directory-views.ts.md#interface-estimatedTokens) | function | ×2 | ×2 |  | `packages/memory-store/ts/repo_map/scouting/directory-views.ts:95-97` |
| [`groupDirectories`](scouting/directory-views.ts.md#interface-groupDirectories) | function | ×2 | ×2 | Groups consecutive directories up to `targetTokens`; a single larger one is a group of its own. | `packages/memory-store/ts/repo_map/scouting/directory-views.ts:100-116` |
| [`mapWithConcurrency`](scouting/scout-rounds.ts.md#interface-mapWithConcurrency) | function | ×2 | ×2 | Results in item order. | `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts:240-256` |
| [`measureTokens`](scouting/measure.ts.md#interface-measureTokens) | function | ×2 | ×2 |  | `packages/memory-store/ts/repo_map/scouting/measure.ts:54-75` |
| [`onOneLine`](scouting/report-lines.ts.md#interface-onOneLine) | function | ×2 | ×8 |  | `packages/memory-store/ts/repo_map/scouting/report-lines.ts:4-6` |
| [`readDirectoryViewTexts`](scouting/directory-views.ts.md#interface-readDirectoryViewTexts) | function | ×2 | ×5 | Maps each directory to its view text. | `packages/memory-store/ts/repo_map/scouting/directory-views.ts:80-93` |
| [`textAt`](scouting/report-block.ts.md#interface-textAt) | function | ×2 | ×8 |  | `packages/memory-store/ts/repo_map/scouting/report-block.ts:45-49` |
| [`writeGroupPack`](scouting/pack.ts.md#interface-writeGroupPack) | function | ×2 | ×2 |  | `packages/memory-store/ts/repo_map/scouting/pack.ts:47-57` |
| [`GroupPack`](scouting/types.ts.md#interface-GroupPack) | interface | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/scouting/types.ts:30-37` |
| [`SizedDirectory`](scouting/directory-views.ts.md#interface-SizedDirectory) | interface | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/scouting/directory-views.ts:11-15` |
| [`choiceAt`](scouting/report-block.ts.md#interface-choiceAt) | function | ×1 | ×2 |  | `packages/memory-store/ts/repo_map/scouting/report-block.ts:51-55` |
| [`costLines`](scouting/report-lines.ts.md#interface-costLines) | function | ×1 | ×1 | Empty when no run carried a cost. | `packages/memory-store/ts/repo_map/scouting/report-lines.ts:44-49` |
| [`parentOf`](scouting/directory-views.ts.md#interface-parentOf) | function | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/scouting/directory-views.ts:21-24` |
| [`startedScoutCount`](scouting/report-lines.ts.md#interface-startedScoutCount) | function | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/scouting/report-lines.ts:35-37` |
| [`wrongValue`](scouting/report-block.ts.md#interface-wrongValue) | constant | ×1 | ×2 |  | `packages/memory-store/ts/repo_map/scouting/report-block.ts:57-58` |

**`ScoutRun`** · `packages/memory-store/ts/repo_map/scouting/types.ts:39-49` · interface · ×10 files · ×19 uses

```ts
export interface ScoutRun
```

**`isInScope`** · `packages/memory-store/ts/repo_map/scouting/measure.ts:18-20` · function · ×6 files · ×8 uses

```ts
export function isInScope(path: string, scope: readonly string[]): boolean
```

Whether `path` is one of `scope` or lies below one; an empty scope holds everything.

**`Group`** · `packages/memory-store/ts/repo_map/scouting/types.ts:19-28` · interface · ×4 files · ×7 uses

```ts
export interface Group
```

**`ScoutPass`** · `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts:22-31` · interface · ×4 files · ×4 uses

```ts
export interface ScoutPass
```

What a pass supplies to run its scouts.

**`effortLines`** · `packages/memory-store/ts/repo_map/scouting/report-lines.ts:27-33` · function · ×4 files · ×4 uses

```ts
export function effortLines(passLabel: string, scoutRuns: readonly ScoutRun[], wallTimeSeconds: number): string[]
```

**`pathListLines`** · `packages/memory-store/ts/repo_map/scouting/report-lines.ts:8-11` · function · ×4 files · ×24 uses

```ts
export function pathListLines(title: string, paths: readonly string[]): string[]
```

**`runScoutJobs`** · `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts:98-117` · function · ×4 files · ×4 uses

```ts
export async function runScoutJobs(pass: ScoutPass, jobs: readonly ScoutJob[]): Promise<JobOutcome[]>
```

One scout per job; a job with missed paths whose scout has ended gets one retry for those paths. A failed scout does
not stop the others. Outcomes in job order.

**`scoutFailureLines`** · `packages/memory-store/ts/repo_map/scouting/report-lines.ts:39-41` · function · ×4 files · ×5 uses

```ts
export function scoutFailureLines(scoutRuns: readonly ScoutRun[]): string[]
```

**`MAX_CONCURRENT_SCOUTS`** · `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts:8` · constant · ×3 files · ×2 uses

```ts
export const MAX_CONCURRENT_SCOUTS
```

A scout queued inside the factory would use up its time limit before it ran

**`REPORT_SHAPE_RULES`** · `packages/memory-store/ts/repo_map/scouting/report-block.ts:9-14` · constant · ×3 files · ×4 uses

```ts
export const REPORT_SHAPE_RULES: readonly string[]
```

Task lines that ask for a report `lastJsonBlock` reads; the form of the block follows them.

**`ScoutRequest`** · `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts:17-19` · type · ×3 files · ×3 uses

```ts
export type ScoutRequest
```

What one scout is asked for; `length` is that of its report, default "brief".

**`SizedFile`** · `packages/memory-store/ts/repo_map/scouting/types.ts:3-8` · interface · ×3 files · ×4 uses

```ts
export interface SizedFile
```

**`findingCountLine`** · `packages/memory-store/ts/repo_map/scouting/report-lines.ts:23-25` · function · ×3 files · ×3 uses

```ts
export function findingCountLine(findingCount: number): string
```

`findingCount` leaves out findings that were already recorded.

**`lastJsonBlock`** · `packages/memory-store/ts/repo_map/scouting/report-block.ts:17-24` · function · ×3 files · ×3 uses

```ts
export function lastJsonBlock(report: string): unknown
```

Parses the last fenced `json` block, since a scout may show other blocks before it.

**`leftOverText`** · `packages/memory-store/ts/repo_map/scouting/report-lines.ts:18-20` · function · ×3 files · ×3 uses

```ts
export function leftOverText({ name, reason }: { name: string; reason: string }): string
```

**`listAt`** · `packages/memory-store/ts/repo_map/scouting/report-block.ts:40-43` · function · ×3 files · ×8 uses

```ts
export function listAt<Entry>(value: unknown, place: string, entryAt: (entry: unknown, place: string) => Entry): Entry[]
```

**`objectAt`** · `packages/memory-store/ts/repo_map/scouting/report-block.ts:34-38` · function · ×3 files · ×9 uses

```ts
export function objectAt(value: unknown, place: string): Record<string, unknown>
```

**`plannedGroupLines`** · `packages/memory-store/ts/repo_map/scouting/report-lines.ts:13-16` · function · ×3 files · ×3 uses

```ts
export function plannedGroupLines(groups: readonly (readonly string[])[]): string[]
```

**`splitIntoGroups`** · `packages/memory-store/ts/repo_map/scouting/split.ts:29-42` · function · ×3 files · ×3 uses

```ts
export function splitIntoGroups(files: readonly SizedFile[], targetTokens: number): Group[]
```

Every file lands in one group; groups and files follow the tree (own files before subdirectories, names by code
unit), whatever the input order. Only a single file above 1.5 times `targetTokens` makes a group that large.

**`writeParts`** · `packages/memory-store/ts/repo_map/scouting/pack.ts:40-45` · function · ×3 files · ×4 uses

```ts
export async function writeParts(directory: string, name: string, text: string): Promise<string[]>
```

Writes `text` as `<name>-001.txt`, ... into the existing `directory` and returns the paths in reading order.

**`JobLog`** · `packages/memory-store/ts/repo_map/scouting/job-log.ts:17-49` · class · ×2 files · ×2 uses

```ts
export class JobLog<F extends JobFields>
```

**`ScoutJob`** · `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts:33-38` · interface · ×2 files · ×2 uses

```ts
export interface ScoutJob
```

**`awaitScout`** · `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts:120-122` · function · ×2 files · ×2 uses

```ts
export function awaitScout(factoryCommand: string, scoutId: string): Promise<ScoutRun>
```

Waits for a scout started earlier, at most SCOUT_TIME_LIMIT_MS from now.

**`depthOf`** · `packages/memory-store/ts/repo_map/scouting/directory-views.ts:17-19` · function · ×2 files · ×5 uses

```ts
export function depthOf(directoryPath: string): number
```

**`estimatedTokens`** · `packages/memory-store/ts/repo_map/scouting/directory-views.ts:95-97` · function · ×2 files · ×2 uses

```ts
export function estimatedTokens(text: string): number
```

**`groupDirectories`** · `packages/memory-store/ts/repo_map/scouting/directory-views.ts:100-116` · function · ×2 files · ×2 uses

```ts
export function groupDirectories(directories: readonly SizedDirectory[], targetTokens: number): SizedDirectory[][]
```

Groups consecutive directories up to `targetTokens`; a single larger one is a group of its own.

**`mapWithConcurrency`** · `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts:240-256` · function · ×2 files · ×2 uses

```ts
export async function mapWithConcurrency<Item, Result>(
  items: readonly Item[],
  concurrency: number,
  transform: (item: Item) => Promise<Result>,
): Promise<Result[]>
```

Results in item order.

**`measureTokens`** · `packages/memory-store/ts/repo_map/scouting/measure.ts:54-75` · function · ×2 files · ×2 uses

```ts
export async function measureTokens(
  repositoryDir: string,
  candidatePaths: readonly string[],
  workDirectory: string,
): Promise<Measurement>
```

**`onOneLine`** · `packages/memory-store/ts/repo_map/scouting/report-lines.ts:4-6` · function · ×2 files · ×8 uses

```ts
export function onOneLine(text: string): string
```

**`readDirectoryViewTexts`** · `packages/memory-store/ts/repo_map/scouting/directory-views.ts:80-93` · function · ×2 files · ×5 uses

```ts
export async function readDirectoryViewTexts(
  repositoryDir: string,
  directories: readonly string[],
): Promise<Map<string, string>>
```

Maps each directory to its view text.

**`textAt`** · `packages/memory-store/ts/repo_map/scouting/report-block.ts:45-49` · function · ×2 files · ×8 uses

```ts
export function textAt(value: unknown, place: string): string
```

**`writeGroupPack`** · `packages/memory-store/ts/repo_map/scouting/pack.ts:47-57` · function · ×2 files · ×2 uses

```ts
export async function writeGroupPack(repositoryDir: string, paths: readonly string[], packDirectory: string): Promise<GroupPack>
```

**`GroupPack`** · `packages/memory-store/ts/repo_map/scouting/types.ts:30-37` · interface · ×1 files · ×1 uses

```ts
export interface GroupPack
```

**`SizedDirectory`** · `packages/memory-store/ts/repo_map/scouting/directory-views.ts:11-15` · interface · ×1 files · ×1 uses

```ts
export interface SizedDirectory
```

**`choiceAt`** · `packages/memory-store/ts/repo_map/scouting/report-block.ts:51-55` · function · ×1 files · ×2 uses

```ts
export function choiceAt<Choice extends string>(value: unknown, place: string, choices: readonly Choice[]): Choice
```

**`costLines`** · `packages/memory-store/ts/repo_map/scouting/report-lines.ts:44-49` · function · ×1 files · ×1 uses

```ts
export function costLines(scoutRuns: readonly ScoutRun[]): string[]
```

Empty when no run carried a cost.

**`parentOf`** · `packages/memory-store/ts/repo_map/scouting/directory-views.ts:21-24` · function · ×1 files · ×1 uses

```ts
export function parentOf(path: string): string
```

**`startedScoutCount`** · `packages/memory-store/ts/repo_map/scouting/report-lines.ts:35-37` · function · ×1 files · ×1 uses

```ts
export function startedScoutCount(scoutRuns: readonly ScoutRun[]): number
```

**`wrongValue`** · `packages/memory-store/ts/repo_map/scouting/report-block.ts:57-58` · constant · ×1 files · ×2 uses

```ts
export const wrongValue
```
