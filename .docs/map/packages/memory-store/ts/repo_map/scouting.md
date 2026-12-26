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
| [`directory-views.ts`](scouting/directory-views.ts.md) | What a scout that writes or checks overviews is shown of a directory: its view text, the text's estimated tokens and… |
| [`job-log.ts`](scouting/job-log.ts.md)                 | The log of scouting jobs in the map's store: one item per scout, open until its settlement is filled in. |
| [`measure.ts`](scouting/measure.ts.md)                 | Measure: how many Repomix tokens each of the given files is, and whether a path lies in a run's scope. |
| [`pack.ts`](scouting/pack.ts.md)                       | Packs a group's files for a scout: a header of each file's repo-map content hash, then Repomix's xml pack, delivered as… |
| [`report-block.ts`](scouting/report-block.ts.md)       | The JSON block a scout ends its report with: the rules that ask for it, and the readers of the block and its values. |
| [`report-lines.ts`](scouting/report-lines.ts.md)       | The lines every scouting pass words alike in the listing of a dry run and in the report of a run (pure). |
| [`scout-rounds.ts`](scouting/scout-rounds.ts.md)       | The scout engine: starts scouts through the factory command, waits for each to end, checks every job through its pass… |
| [`split.ts`](scouting/split.ts.md)                     | Pure split of measured files into scout groups near a token target. |
| [`types.ts`](scouting/types.ts.md)                     | Shapes the scouting modules and their callers pass around (types only, no behaviour). |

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
| [`ScoutRun`](scouting/types.ts.md#interface-ScoutRun) | interface | ×10 | ×19 | One started scout. failure: null when the factory answered a scout in state done, else the reason as text. costDollars:… | `packages/memory-store/ts/repo_map/scouting/types.ts:37-43` |
| [`isInScope`](scouting/measure.ts.md#interface-isInScope) | function | ×6 | ×8 | Whether `path` is one of `scope` or lies below one; an empty scope holds everything. | `packages/memory-store/ts/repo_map/scouting/measure.ts:27-29` |
| [`Group`](scouting/types.ts.md#interface-Group) | interface | ×4 | ×7 | index 1-based in run order; parts: the labels of its parts in tree order; files in tree order; tokens: their sum. | `packages/memory-store/ts/repo_map/scouting/types.ts:22-27` |
| [`ScoutPass`](scouting/scout-rounds.ts.md#interface-ScoutPass) | interface | ×4 | ×4 | What a pass supplies to run its scouts. | `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts:40-49` |
| [`effortLines`](scouting/report-lines.ts.md#interface-effortLines) | function | ×4 | ×4 | Scouts, wall time and cost of a pass that also collects the scouts an aborted run left open. | `packages/memory-store/ts/repo_map/scouting/report-lines.ts:35-41` |
| [`pathListLines`](scouting/report-lines.ts.md#interface-pathListLines) | function | ×4 | ×24 |  | `packages/memory-store/ts/repo_map/scouting/report-lines.ts:15-18` |
| [`runScoutJobs`](scouting/scout-rounds.ts.md#interface-runScoutJobs) | function | ×4 | ×4 | One scout per job, checked; then one retry per job with missed paths whose scout ended, for those paths only, checked… | `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts:114-132` |
| [`scoutFailureLines`](scouting/report-lines.ts.md#interface-scoutFailureLines) | function | ×4 | ×5 |  | `packages/memory-store/ts/repo_map/scouting/report-lines.ts:47-49` |
| [`MAX_CONCURRENT_SCOUTS`](scouting/scout-rounds.ts.md#interface-MAX_CONCURRENT_SCOUTS) | constant | ×3 | ×2 |  | `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts:25` |
| [`REPORT_SHAPE_RULES`](scouting/report-block.ts.md#interface-REPORT_SHAPE_RULES) | constant | ×3 | ×4 | Lines of a scout's concern: the shape of a report `lastJsonBlock` reads; the form of the block follows them. | `packages/memory-store/ts/repo_map/scouting/report-block.ts:13-18` |
| [`ScoutRequest`](scouting/scout-rounds.ts.md#interface-ScoutRequest) | interface | ×3 | ×3 | What one scout is asked for. writes: the `writes` param of scouts.start, left out of the params when undefined. length:… | `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts:32-37` |
| [`SizedFile`](scouting/types.ts.md#interface-SizedFile) | interface | ×3 | ×4 | A file of the map with its Repomix token count; path repository-relative POSIX. | `packages/memory-store/ts/repo_map/scouting/types.ts:9-12` |
| [`findingCountLine`](scouting/report-lines.ts.md#interface-findingCountLine) | function | ×3 | ×3 | Without those an earlier run or an earlier load of the same report had added. | `packages/memory-store/ts/repo_map/scouting/report-lines.ts:30-32` |
| [`lastJsonBlock`](scouting/report-block.ts.md#interface-lastJsonBlock) | function | ×3 | ×3 | The parsed block; throws an Error saying what is wrong with it. | `packages/memory-store/ts/repo_map/scouting/report-block.ts:21-28` |
| [`leftOverText`](scouting/report-lines.ts.md#interface-leftOverText) | function | ×3 | ×3 |  | `packages/memory-store/ts/repo_map/scouting/report-lines.ts:25-27` |
| [`listAt`](scouting/report-block.ts.md#interface-listAt) | function | ×3 | ×8 |  | `packages/memory-store/ts/repo_map/scouting/report-block.ts:44-47` |
| [`objectAt`](scouting/report-block.ts.md#interface-objectAt) | function | ×3 | ×9 |  | `packages/memory-store/ts/repo_map/scouting/report-block.ts:38-42` |
| [`plannedGroupLines`](scouting/report-lines.ts.md#interface-plannedGroupLines) | function | ×3 | ×3 |  | `packages/memory-store/ts/repo_map/scouting/report-lines.ts:20-23` |
| [`splitIntoGroups`](scouting/split.ts.md#interface-splitIntoGroups) | function | ×3 | ×3 | Split `files` into groups of about `targetTokens` tokens each. | `packages/memory-store/ts/repo_map/scouting/split.ts:36-49` |
| [`writeParts`](scouting/pack.ts.md#interface-writeParts) | function | ×3 | ×4 | Writes `text` as part files `&lt;name>-001.txt`, ... into the existing `directory`; their paths in reading order. | `packages/memory-store/ts/repo_map/scouting/pack.ts:48-53` |
| [`JobLog`](scouting/job-log.ts.md#interface-JobLog) | class | ×2 | ×2 |  | `packages/memory-store/ts/repo_map/scouting/job-log.ts:25-62` |
| [`ScoutJob`](scouting/scout-rounds.ts.md#interface-ScoutJob) | interface | ×2 | ×2 | The paths one scout is asked for (files or directories); deliveryDirectory: absolute, of the first run. | `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts:52-55` |
| [`awaitScout`](scouting/scout-rounds.ts.md#interface-awaitScout) | function | ×2 | ×2 | The run of a scout started earlier, once it ended or SCOUT_TIME_LIMIT_MS from now is over. | `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts:135-137` |
| [`depthOf`](scouting/directory-views.ts.md#interface-depthOf) | function | ×2 | ×5 | The number of segments of a directory path; the root "" is 0. | `packages/memory-store/ts/repo_map/scouting/directory-views.ts:25-27` |
| [`estimatedTokens`](scouting/directory-views.ts.md#interface-estimatedTokens) | function | ×2 | ×2 | Pure: characters / 4, rounded up. An estimate: this code has no tokenizer and calls none. | `packages/memory-store/ts/repo_map/scouting/directory-views.ts:111-113` |
| [`groupDirectories`](scouting/directory-views.ts.md#interface-groupDirectories) | function | ×2 | ×2 | Pure: consecutive runs of `directories` (sorted by path, code unit): a directory joins the open run unless the run is… | `packages/memory-store/ts/repo_map/scouting/directory-views.ts:116-132` |
| [`mapWithConcurrency`](scouting/scout-rounds.ts.md#interface-mapWithConcurrency) | function | ×2 | ×2 | `transform` over `items` with at most `concurrency` calls open at once; results in item order. | `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts:251-267` |
| [`measureTokens`](scouting/measure.ts.md#interface-measureTokens) | function | ×2 | ×2 | Runs Repomix over exactly `candidatePaths`; a candidate absent from the tree is `skipped`. | `packages/memory-store/ts/repo_map/scouting/measure.ts:65-85` |
| [`onOneLine`](scouting/report-lines.ts.md#interface-onOneLine) | function | ×2 | ×8 |  | `packages/memory-store/ts/repo_map/scouting/report-lines.ts:11-13` |
| [`readDirectoryViewTexts`](scouting/directory-views.ts.md#interface-readDirectoryViewTexts) | function | ×2 | ×5 | The view text of each of `directories` as the map is now: path -> text. | `packages/memory-store/ts/repo_map/scouting/directory-views.ts:95-108` |
| [`textAt`](scouting/report-block.ts.md#interface-textAt) | function | ×2 | ×8 | Refuses a blank text. | `packages/memory-store/ts/repo_map/scouting/report-block.ts:50-54` |
| [`writeGroupPack`](scouting/pack.ts.md#interface-writeGroupPack) | function | ×2 | ×2 | Packs exactly `paths` into `packDirectory` (created). | `packages/memory-store/ts/repo_map/scouting/pack.ts:56-66` |
| [`GroupPack`](scouting/types.ts.md#interface-GroupPack) | interface | ×1 | ×1 | directory: absolute, outside the repository; partPaths: absolute, in reading order; entryCandidates: the packed files… | `packages/memory-store/ts/repo_map/scouting/types.ts:30-34` |
| [`SizedDirectory`](scouting/directory-views.ts.md#interface-SizedDirectory) | interface | ×1 | ×1 | A directory of the map with the estimated tokens of its view text; path "" = the root. | `packages/memory-store/ts/repo_map/scouting/directory-views.ts:19-22` |
| [`choiceAt`](scouting/report-block.ts.md#interface-choiceAt) | function | ×1 | ×2 |  | `packages/memory-store/ts/repo_map/scouting/report-block.ts:56-60` |
| [`costLines`](scouting/report-lines.ts.md#interface-costLines) | function | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/scouting/report-lines.ts:51-56` |
| [`parentOf`](scouting/directory-views.ts.md#interface-parentOf) | function | ×1 | ×1 | The directory holding `path`; the root "" for a top-level path. | `packages/memory-store/ts/repo_map/scouting/directory-views.ts:30-33` |
| [`startedScoutCount`](scouting/report-lines.ts.md#interface-startedScoutCount) | function | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/scouting/report-lines.ts:43-45` |
| [`wrongValue`](scouting/report-block.ts.md#interface-wrongValue) | constant | ×1 | ×2 |  | `packages/memory-store/ts/repo_map/scouting/report-block.ts:62-63` |

**`ScoutRun`** · `packages/memory-store/ts/repo_map/scouting/types.ts:37-43` · interface · ×10 files · ×19 uses

```ts
export interface ScoutRun
```

One started scout. failure: null when the factory answered a scout in state done, else the reason as text. costDollars: scout.usage.cost of the answer, null when absent. report: the whole report of a scout in state done, else null. mayStillRun: the engine stopped waiting without having seen a final state.

**`isInScope`** · `packages/memory-store/ts/repo_map/scouting/measure.ts:27-29` · function · ×6 files · ×8 uses

```ts
export function isInScope(path: string, scope: readonly string[]): boolean
```

Whether `path` is one of `scope` or lies below one; an empty scope holds everything.

**`Group`** · `packages/memory-store/ts/repo_map/scouting/types.ts:22-27` · interface · ×4 files · ×7 uses

```ts
export interface Group
```

index 1-based in run order; parts: the labels of its parts in tree order; files in tree order; tokens: their sum.

**`ScoutPass`** · `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts:40-49` · interface · ×4 files · ×4 uses

```ts
export interface ScoutPass
```

What a pass supplies to run its scouts.

**`effortLines`** · `packages/memory-store/ts/repo_map/scouting/report-lines.ts:35-41` · function · ×4 files · ×4 uses

```ts
export function effortLines(passLabel: string, scoutRuns: readonly ScoutRun[], wallTimeSeconds: number): string[]
```

Scouts, wall time and cost of a pass that also collects the scouts an aborted run left open.

**`pathListLines`** · `packages/memory-store/ts/repo_map/scouting/report-lines.ts:15-18` · function · ×4 files · ×24 uses

```ts
export function pathListLines(title: string, paths: readonly string[]): string[]
```

**`runScoutJobs`** · `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts:114-132` · function · ×4 files · ×4 uses

```ts
export async function runScoutJobs(pass: ScoutPass, jobs: readonly ScoutJob[]): Promise<JobOutcome[]>
```

One scout per job, checked; then one retry per job with missed paths whose scout ended, for those paths only, checked again. Outcomes in job order.

**`scoutFailureLines`** · `packages/memory-store/ts/repo_map/scouting/report-lines.ts:47-49` · function · ×4 files · ×5 uses

```ts
export function scoutFailureLines(scoutRuns: readonly ScoutRun[]): string[]
```

**`MAX_CONCURRENT_SCOUTS`** · `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts:25` · constant · ×3 files · ×2 uses

```ts
export const MAX_CONCURRENT_SCOUTS
```

**`REPORT_SHAPE_RULES`** · `packages/memory-store/ts/repo_map/scouting/report-block.ts:13-18` · constant · ×3 files · ×4 uses

```ts
export const REPORT_SHAPE_RULES: readonly string[]
```

Lines of a scout's concern: the shape of a report `lastJsonBlock` reads; the form of the block follows them.

**`ScoutRequest`** · `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts:32-37` · interface · ×3 files · ×3 uses

```ts
export interface ScoutRequest
```

What one scout is asked for. writes: the `writes` param of scouts.start, left out of the params when undefined. length: of the report, default brief. role: the `role` param, default scout, left out likewise.

**`SizedFile`** · `packages/memory-store/ts/repo_map/scouting/types.ts:9-12` · interface · ×3 files · ×4 uses

```ts
export interface SizedFile
```

A file of the map with its Repomix token count; path repository-relative POSIX.

**`findingCountLine`** · `packages/memory-store/ts/repo_map/scouting/report-lines.ts:30-32` · function · ×3 files · ×3 uses

```ts
export function findingCountLine(findingCount: number): string
```

Without those an earlier run or an earlier load of the same report had added.

**`lastJsonBlock`** · `packages/memory-store/ts/repo_map/scouting/report-block.ts:21-28` · function · ×3 files · ×3 uses

```ts
export function lastJsonBlock(report: string): unknown
```

The parsed block; throws an Error saying what is wrong with it.

**`leftOverText`** · `packages/memory-store/ts/repo_map/scouting/report-lines.ts:25-27` · function · ×3 files · ×3 uses

```ts
export function leftOverText({ name, reason }: { name: string; reason: string }): string
```

**`listAt`** · `packages/memory-store/ts/repo_map/scouting/report-block.ts:44-47` · function · ×3 files · ×8 uses

```ts
export function listAt<Entry>(value: unknown, place: string, entryAt: (entry: unknown, place: string) => Entry): Entry[]
```

**`objectAt`** · `packages/memory-store/ts/repo_map/scouting/report-block.ts:38-42` · function · ×3 files · ×9 uses

```ts
export function objectAt(value: unknown, place: string): Record<string, unknown>
```

**`plannedGroupLines`** · `packages/memory-store/ts/repo_map/scouting/report-lines.ts:20-23` · function · ×3 files · ×3 uses

```ts
export function plannedGroupLines(groups: readonly (readonly string[])[]): string[]
```

**`splitIntoGroups`** · `packages/memory-store/ts/repo_map/scouting/split.ts:36-49` · function · ×3 files · ×3 uses

```ts
export function splitIntoGroups(files: readonly SizedFile[], targetTokens: number): Group[]
```

Split `files` into groups of about `targetTokens` tokens each.

**`writeParts`** · `packages/memory-store/ts/repo_map/scouting/pack.ts:48-53` · function · ×3 files · ×4 uses

```ts
export async function writeParts(directory: string, name: string, text: string): Promise<string[]>
```

Writes `text` as part files `<name>-001.txt`, ... into the existing `directory`; their paths in reading order.

**`JobLog`** · `packages/memory-store/ts/repo_map/scouting/job-log.ts:25-62` · class · ×2 files · ×2 uses

```ts
export class JobLog<F extends JobFields>
```

**`ScoutJob`** · `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts:52-55` · interface · ×2 files · ×2 uses

```ts
export interface ScoutJob
```

The paths one scout is asked for (files or directories); deliveryDirectory: absolute, of the first run.

**`awaitScout`** · `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts:135-137` · function · ×2 files · ×2 uses

```ts
export function awaitScout(factoryCommand: string, scoutId: string): Promise<ScoutRun>
```

The run of a scout started earlier, once it ended or SCOUT_TIME_LIMIT_MS from now is over.

**`depthOf`** · `packages/memory-store/ts/repo_map/scouting/directory-views.ts:25-27` · function · ×2 files · ×5 uses

```ts
export function depthOf(directoryPath: string): number
```

The number of segments of a directory path; the root "" is 0.

**`estimatedTokens`** · `packages/memory-store/ts/repo_map/scouting/directory-views.ts:111-113` · function · ×2 files · ×2 uses

```ts
export function estimatedTokens(text: string): number
```

Pure: characters / 4, rounded up. An estimate: this code has no tokenizer and calls none.

**`groupDirectories`** · `packages/memory-store/ts/repo_map/scouting/directory-views.ts:116-132` · function · ×2 files · ×2 uses

```ts
export function groupDirectories(directories: readonly SizedDirectory[], targetTokens: number): SizedDirectory[][]
```

Pure: consecutive runs of `directories` (sorted by path, code unit): a directory joins the open run unless the run is non-empty and adding it would exceed targetTokens.

**`mapWithConcurrency`** · `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts:251-267` · function · ×2 files · ×2 uses

```ts
export async function mapWithConcurrency<Item, Result>(
  items: readonly Item[],
  concurrency: number,
  transform: (item: Item) => Promise<Result>,
): Promise<Result[]>
```

`transform` over `items` with at most `concurrency` calls open at once; results in item order.

**`measureTokens`** · `packages/memory-store/ts/repo_map/scouting/measure.ts:65-85` · function · ×2 files · ×2 uses

```ts
export async function measureTokens(
  repositoryDir: string,
  candidatePaths: readonly string[],
  workDirectory: string,
): Promise<Measurement>
```

Runs Repomix over exactly `candidatePaths`; a candidate absent from the tree is `skipped`.

**`onOneLine`** · `packages/memory-store/ts/repo_map/scouting/report-lines.ts:11-13` · function · ×2 files · ×8 uses

```ts
export function onOneLine(text: string): string
```

**`readDirectoryViewTexts`** · `packages/memory-store/ts/repo_map/scouting/directory-views.ts:95-108` · function · ×2 files · ×5 uses

```ts
export async function readDirectoryViewTexts(
  repositoryDir: string,
  directories: readonly string[],
): Promise<Map<string, string>>
```

The view text of each of `directories` as the map is now: path -> text.

**`textAt`** · `packages/memory-store/ts/repo_map/scouting/report-block.ts:50-54` · function · ×2 files · ×8 uses

```ts
export function textAt(value: unknown, place: string): string
```

Refuses a blank text.

**`writeGroupPack`** · `packages/memory-store/ts/repo_map/scouting/pack.ts:56-66` · function · ×2 files · ×2 uses

```ts
export async function writeGroupPack(repositoryDir: string, paths: readonly string[], packDirectory: string): Promise<GroupPack>
```

Packs exactly `paths` into `packDirectory` (created).

**`GroupPack`** · `packages/memory-store/ts/repo_map/scouting/types.ts:30-34` · interface · ×1 files · ×1 uses

```ts
export interface GroupPack
```

directory: absolute, outside the repository; partPaths: absolute, in reading order; entryCandidates: the packed files no file of the map imports, in the given order.

**`SizedDirectory`** · `packages/memory-store/ts/repo_map/scouting/directory-views.ts:19-22` · interface · ×1 files · ×1 uses

```ts
export interface SizedDirectory
```

A directory of the map with the estimated tokens of its view text; path "" = the root.

**`choiceAt`** · `packages/memory-store/ts/repo_map/scouting/report-block.ts:56-60` · function · ×1 files · ×2 uses

```ts
export function choiceAt<Choice extends string>(value: unknown, place: string, choices: readonly Choice[]): Choice
```

**`costLines`** · `packages/memory-store/ts/repo_map/scouting/report-lines.ts:51-56` · function · ×1 files · ×1 uses

```ts
export function costLines(scoutRuns: readonly ScoutRun[]): string[]
```

**`parentOf`** · `packages/memory-store/ts/repo_map/scouting/directory-views.ts:30-33` · function · ×1 files · ×1 uses

```ts
export function parentOf(path: string): string
```

The directory holding `path`; the root "" for a top-level path.

**`startedScoutCount`** · `packages/memory-store/ts/repo_map/scouting/report-lines.ts:43-45` · function · ×1 files · ×1 uses

```ts
export function startedScoutCount(scoutRuns: readonly ScoutRun[]): number
```

**`wrongValue`** · `packages/memory-store/ts/repo_map/scouting/report-block.ts:62-63` · constant · ×1 files · ×2 uses

```ts
export const wrongValue
```
