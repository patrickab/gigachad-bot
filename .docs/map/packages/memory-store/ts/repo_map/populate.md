# `packages/memory-store/ts/repo_map/populate`

The `repo-map populate` command: has agents write and check a repository's map and, on request, explore its code.

It fills a map in bulk instead of file by file. The writing is done by scouts, read-only agents that the agent factory starts on request.

A run first finds the files that need a note, measures their size and divides them into groups one scout can handle. Each group's source is packed into text parts, and a scout writes the notes from them. Other scouts then check the notes against the source, before overviews are written from them. Overviews follow from the deepest directories up, because each one builds on the overviews below it, and are checked as well. After each writing round the map itself, not the scout's report, shows what was written, and missed paths get one retry unless their scout may still run. In a run with a named exploration, further scouts then search the code for findings and judges settle them. Finally the map is rendered into the repository's `.docs` and a report names everything missed, unchecked, skipped, too large or left over. A dry run starts no scout and renders nothing: it lists what each pass would do. A run can also be limited to one of its passes. The temporary work directory is kept when the run is incomplete.

## Boundaries

- The run itself is started by the command line only; its scout engine, packing and report reading also serve `ts/repo_map/checks` and `ts/repo_map/explore`
- Writes nothing into the repository except the rendered map; Repomix must always get an output path outside it

## Where to change

- Change what note-writing scouts are told or how their work is checked: `packages/memory-store/ts/repo_map/populate/fan-out.ts`
- Change what overview-writing scouts are told or shown: `packages/memory-store/ts/repo_map/populate/overview-pass.ts`, `packages/memory-store/ts/repo_map/populate/overview-views.ts`
- Change how many scouts run at once, or how failures are retried: `packages/memory-store/ts/repo_map/populate/scout-rounds.ts`
- Change how much work one scout gets: `packages/memory-store/ts/repo_map/populate/overview-views.ts`, `packages/memory-store/ts/repo_map/populate/split.ts`
- Change the order of the passes or when a run counts as complete: `packages/memory-store/ts/repo_map/populate/populate.ts`

## Parent

- [`packages/memory-store/ts/repo_map/`](../repo_map.md)

## Contents

| Name                                                 | Description |
| ---------------------------------------------------- | --- |
| [`fan-out.ts`](populate/fan-out.ts.md)               | Has scouts (read-only agents) write the file notes of a populate run, one scout per group of files. |
| [`measure.ts`](populate/measure.ts.md)               | Decides which files a populate run writes notes for and measures how many tokens each one has. |
| [`overview-pass.ts`](populate/overview-pass.ts.md)   | Has scouts (read-only agents) write the directory overviews of a populate run, from the deepest level up. |
| [`overview-views.ts`](populate/overview-views.ts.md) | Decides which directories need an overview and prepares the text a scout reads to write one. |
| [`pack.ts`](populate/pack.ts.md)                     | Packs the source of a group of files into text parts small enough for an agent to read one per call. |
| [`populate.ts`](populate/populate.ts.md)             | Runs `repo-map populate`: has a map's pages written and checked, the code explored on request, and the map rendered. |
| [`report-block.ts`](populate/report-block.ts.md)     | Asks agents to end their report with a JSON block, and reads that block with errors that name the faulty place. |
| [`report.ts`](populate/report.ts.md)                 | Formats what `repo-map populate` prints: the preview of a dry run and the final report of a run. |
| [`scout-rounds.ts`](populate/scout-rounds.ts.md)     | Starts scouts (read-only agents) through the factory, awaits and checks them, and retries once what they missed. |
| [`split.ts`](populate/split.ts.md)                   | Divides the files of a populate run into groups of related files, each about the size one scout can handle. |
| [`test-support.ts`](populate/test-support.ts.md)     | Test helpers that replace the agent factory with a fake command and play the agents that write and check a map. |
| [`types.ts`](populate/types.ts.md)                   | The data shapes the steps of a populate run hand to each other: sizes, groups, packs and scout outcomes. |

## Imports from

- [`packages/memory-store/ts/repo_map/`](../repo_map.md)
- [`packages/memory-store/ts/repo_map/checks/`](checks.md)
- [`packages/memory-store/ts/repo_map/explore/`](explore.md)
- [`packages/memory-store/ts/repo_map/notes/`](notes.md)

## Imported by

- [`packages/memory-store/ts/repo_map/checks/`](checks.md)
- [`packages/memory-store/ts/repo_map/cli/`](cli.md)
- [`packages/memory-store/ts/repo_map/explore/`](explore.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ScoutRun`](populate/types.ts.md#interface-ScoutRun) | interface | ×6 | ×15 | One started scout. failure: null when the factory answered a scout in state done, else the reason as text. costDollars:… | `packages/memory-store/ts/repo_map/populate/types.ts:37-43` |
| [`REPORT_SHAPE_RULES`](populate/report-block.ts.md#interface-REPORT_SHAPE_RULES) | constant | ×4 | ×5 | Lines of a scout's concern: the shape of a report `lastJsonBlock` reads; the form of the block follows them. | `packages/memory-store/ts/repo_map/populate/report-block.ts:13-18` |
| [`ScoutRequest`](populate/scout-rounds.ts.md#interface-ScoutRequest) | interface | ×4 | ×4 | What one scout is asked for. writes: the `writes` param of scouts.start, left out of the params when undefined. length:… | `packages/memory-store/ts/repo_map/populate/scout-rounds.ts:33-37` |
| [`isInScope`](populate/measure.ts.md#interface-isInScope) | function | ×4 | ×5 | Whether `path` is one of `scope` or lies below one; an empty scope holds everything. | `packages/memory-store/ts/repo_map/populate/measure.ts:37-39` |
| [`lastJsonBlock`](populate/report-block.ts.md#interface-lastJsonBlock) | function | ×4 | ×4 | The parsed block; throws an Error saying what is wrong with it. | `packages/memory-store/ts/repo_map/populate/report-block.ts:21-28` |
| [`listAt`](populate/report-block.ts.md#interface-listAt) | function | ×4 | ×9 |  | `packages/memory-store/ts/repo_map/populate/report-block.ts:44-47` |
| [`objectAt`](populate/report-block.ts.md#interface-objectAt) | function | ×4 | ×11 |  | `packages/memory-store/ts/repo_map/populate/report-block.ts:38-42` |
| [`textAt`](populate/report-block.ts.md#interface-textAt) | function | ×3 | ×11 | Refuses a blank text. | `packages/memory-store/ts/repo_map/populate/report-block.ts:50-54` |
| [`writeParts`](populate/pack.ts.md#interface-writeParts) | function | ×3 | ×5 | Writes `text` as part files `&lt;name>-001.txt`, ... into the existing `directory`; their paths in reading order. | `packages/memory-store/ts/repo_map/populate/pack.ts:48-53` |
| [`MAX_CONCURRENT_SCOUTS`](populate/scout-rounds.ts.md#interface-MAX_CONCURRENT_SCOUTS) | constant | ×2 | ×2 |  | `packages/memory-store/ts/repo_map/populate/scout-rounds.ts:26` |
| [`ScoutJob`](populate/scout-rounds.ts.md#interface-ScoutJob) | interface | ×2 | ×2 | The paths one scout is asked for (files or directories); deliveryDirectory: absolute, of the first run. | `packages/memory-store/ts/repo_map/populate/scout-rounds.ts:52-55` |
| [`ScoutPass`](populate/scout-rounds.ts.md#interface-ScoutPass) | interface | ×2 | ×2 | What a pass supplies to run its scouts. | `packages/memory-store/ts/repo_map/populate/scout-rounds.ts:40-49` |
| [`awaitScout`](populate/scout-rounds.ts.md#interface-awaitScout) | function | ×2 | ×2 | The run of a scout started earlier, once it ended or SCOUT_TIME_LIMIT_MS from now is over. | `packages/memory-store/ts/repo_map/populate/scout-rounds.ts:134-136` |
| [`choiceAt`](populate/report-block.ts.md#interface-choiceAt) | function | ×2 | ×4 |  | `packages/memory-store/ts/repo_map/populate/report-block.ts:56-60` |
| [`mapWithConcurrency`](populate/scout-rounds.ts.md#interface-mapWithConcurrency) | function | ×2 | ×2 | `transform` over `items` with at most `concurrency` calls open at once; results in item order. | `packages/memory-store/ts/repo_map/populate/scout-rounds.ts:249-265` |
| [`runScoutJobs`](populate/scout-rounds.ts.md#interface-runScoutJobs) | function | ×2 | ×2 | One scout per job, checked; then one retry per job with missed paths whose scout ended, for those paths only, checked… | `packages/memory-store/ts/repo_map/populate/scout-rounds.ts:113-131` |
| [`splitIntoGroups`](populate/split.ts.md#interface-splitIntoGroups) | function | ×2 | ×2 | Split `files` into groups of about `targetTokens` tokens each. | `packages/memory-store/ts/repo_map/populate/split.ts:37-50` |
| [`DEFAULT_OVERVIEW_TARGET_TOKENS`](populate/overview-views.ts.md#interface-DEFAULT_OVERVIEW_TARGET_TOKENS) | constant | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/populate/overview-views.ts:14` |
| [`DEFAULT_TARGET_TOKENS`](populate/split.ts.md#interface-DEFAULT_TARGET_TOKENS) | constant | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/populate/split.ts:13` |
| [`EXPLORING_PASSES`](populate/populate.ts.md#interface-EXPLORING_PASSES) | constant | ×1 | ×2 | The passes that run only with an exploration, in run order. | `packages/memory-store/ts/repo_map/populate/populate.ts:70` |
| [`PassName`](populate/types.ts.md#interface-PassName) | type | ×1 | ×3 | One pass of a run: writing the notes of files or the overviews of directories, checking both against the source, or a… | `packages/memory-store/ts/repo_map/populate/types.ts:54` |
| [`PopulateOptions`](populate/populate.ts.md#interface-PopulateOptions) | interface | ×1 | ×2 |  | `packages/memory-store/ts/repo_map/populate/populate.ts:72-90` |
| [`PreflightError`](populate/populate.ts.md#interface-PreflightError) | class | ×1 | ×1 | A usage or preflight problem, found before any work started. | `packages/memory-store/ts/repo_map/populate/populate.ts:99` |
| [`SizedFile`](populate/types.ts.md#interface-SizedFile) | interface | ×1 | ×1 | A file of the map with its Repomix token count; path repository-relative POSIX. | `packages/memory-store/ts/repo_map/populate/types.ts:9-12` |
| [`depthOf`](populate/overview-views.ts.md#interface-depthOf) | function | ×1 | ×2 | The number of segments of a directory path; the root "" is 0. | `packages/memory-store/ts/repo_map/populate/overview-views.ts:43-45` |
| [`estimatedTokens`](populate/overview-views.ts.md#interface-estimatedTokens) | function | ×1 | ×1 | Pure: characters / 4, rounded up. An estimate: this code has no tokenizer and calls none. | `packages/memory-store/ts/repo_map/populate/overview-views.ts:156-158` |
| [`groupDirectories`](populate/overview-views.ts.md#interface-groupDirectories) | function | ×1 | ×1 | Pure: consecutive runs of `directories` (sorted by path, code unit): a directory joins the open run unless the run is… | `packages/memory-store/ts/repo_map/populate/overview-views.ts:161-177` |
| [`measureTokens`](populate/measure.ts.md#interface-measureTokens) | function | ×1 | ×1 | Runs Repomix over exactly `candidatePaths`; a candidate absent from the tree is `skipped`. | `packages/memory-store/ts/repo_map/populate/measure.ts:81-101` |
| [`populate`](populate/populate.ts.md#interface-populate) | function | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/populate/populate.ts:128-145` |
| [`readDirectoryViewTexts`](populate/overview-views.ts.md#interface-readDirectoryViewTexts) | function | ×1 | ×2 | The view text of each of `directories` as the map is now: path -> text. | `packages/memory-store/ts/repo_map/populate/overview-views.ts:140-153` |
| [`writeGroupPack`](populate/pack.ts.md#interface-writeGroupPack) | function | ×1 | ×1 | Packs exactly `paths` into `packDirectory` (created). | `packages/memory-store/ts/repo_map/populate/pack.ts:56-66` |
| [`wrongValue`](populate/report-block.ts.md#interface-wrongValue) | constant | ×1 | ×2 |  | `packages/memory-store/ts/repo_map/populate/report-block.ts:62-63` |

**`ScoutRun`** · `packages/memory-store/ts/repo_map/populate/types.ts:37-43` · interface · ×6 files · ×15 uses

```ts
export interface ScoutRun
```

One started scout. failure: null when the factory answered a scout in state done, else the reason as text. costDollars: scout.usage.cost of the answer, null when absent. report: the whole report of a scout in state done, else null. mayStillRun: the engine stopped waiting without having seen a final state.

**`REPORT_SHAPE_RULES`** · `packages/memory-store/ts/repo_map/populate/report-block.ts:13-18` · constant · ×4 files · ×5 uses

```ts
export const REPORT_SHAPE_RULES: readonly string[]
```

Lines of a scout's concern: the shape of a report `lastJsonBlock` reads; the form of the block follows them.

**`ScoutRequest`** · `packages/memory-store/ts/repo_map/populate/scout-rounds.ts:33-37` · interface · ×4 files · ×4 uses

```ts
export interface ScoutRequest
```

What one scout is asked for. writes: the `writes` param of scouts.start, left out of the params when undefined. length: of the report, default brief.

**`isInScope`** · `packages/memory-store/ts/repo_map/populate/measure.ts:37-39` · function · ×4 files · ×5 uses

```ts
export function isInScope(path: string, scope: readonly string[]): boolean
```

Whether `path` is one of `scope` or lies below one; an empty scope holds everything.

**`lastJsonBlock`** · `packages/memory-store/ts/repo_map/populate/report-block.ts:21-28` · function · ×4 files · ×4 uses

```ts
export function lastJsonBlock(report: string): unknown
```

The parsed block; throws an Error saying what is wrong with it.

**`listAt`** · `packages/memory-store/ts/repo_map/populate/report-block.ts:44-47` · function · ×4 files · ×9 uses

```ts
export function listAt<Entry>(value: unknown, place: string, entryAt: (entry: unknown, place: string) => Entry): Entry[]
```

**`objectAt`** · `packages/memory-store/ts/repo_map/populate/report-block.ts:38-42` · function · ×4 files · ×11 uses

```ts
export function objectAt(value: unknown, place: string): Record<string, unknown>
```

**`textAt`** · `packages/memory-store/ts/repo_map/populate/report-block.ts:50-54` · function · ×3 files · ×11 uses

```ts
export function textAt(value: unknown, place: string): string
```

Refuses a blank text.

**`writeParts`** · `packages/memory-store/ts/repo_map/populate/pack.ts:48-53` · function · ×3 files · ×5 uses

```ts
export async function writeParts(directory: string, name: string, text: string): Promise<string[]>
```

Writes `text` as part files `<name>-001.txt`, ... into the existing `directory`; their paths in reading order.

**`MAX_CONCURRENT_SCOUTS`** · `packages/memory-store/ts/repo_map/populate/scout-rounds.ts:26` · constant · ×2 files · ×2 uses

```ts
export const MAX_CONCURRENT_SCOUTS
```

**`ScoutJob`** · `packages/memory-store/ts/repo_map/populate/scout-rounds.ts:52-55` · interface · ×2 files · ×2 uses

```ts
export interface ScoutJob
```

The paths one scout is asked for (files or directories); deliveryDirectory: absolute, of the first run.

**`ScoutPass`** · `packages/memory-store/ts/repo_map/populate/scout-rounds.ts:40-49` · interface · ×2 files · ×2 uses

```ts
export interface ScoutPass
```

What a pass supplies to run its scouts.

**`awaitScout`** · `packages/memory-store/ts/repo_map/populate/scout-rounds.ts:134-136` · function · ×2 files · ×2 uses

```ts
export function awaitScout(factoryCommand: string, scoutId: string): Promise<ScoutRun>
```

The run of a scout started earlier, once it ended or SCOUT_TIME_LIMIT_MS from now is over.

**`choiceAt`** · `packages/memory-store/ts/repo_map/populate/report-block.ts:56-60` · function · ×2 files · ×4 uses

```ts
export function choiceAt<Choice extends string>(value: unknown, place: string, choices: readonly Choice[]): Choice
```

**`mapWithConcurrency`** · `packages/memory-store/ts/repo_map/populate/scout-rounds.ts:249-265` · function · ×2 files · ×2 uses

```ts
export async function mapWithConcurrency<Item, Result>(
  items: readonly Item[],
  concurrency: number,
  transform: (item: Item) => Promise<Result>,
): Promise<Result[]>
```

`transform` over `items` with at most `concurrency` calls open at once; results in item order.

**`runScoutJobs`** · `packages/memory-store/ts/repo_map/populate/scout-rounds.ts:113-131` · function · ×2 files · ×2 uses

```ts
export async function runScoutJobs(pass: ScoutPass, jobs: readonly ScoutJob[]): Promise<JobOutcome[]>
```

One scout per job, checked; then one retry per job with missed paths whose scout ended, for those paths only, checked again. Outcomes in job order.

**`splitIntoGroups`** · `packages/memory-store/ts/repo_map/populate/split.ts:37-50` · function · ×2 files · ×2 uses

```ts
export function splitIntoGroups(files: readonly SizedFile[], targetTokens: number): Group[]
```

Split `files` into groups of about `targetTokens` tokens each.

**`DEFAULT_OVERVIEW_TARGET_TOKENS`** · `packages/memory-store/ts/repo_map/populate/overview-views.ts:14` · constant · ×1 files · ×1 uses

```ts
export const DEFAULT_OVERVIEW_TARGET_TOKENS
```

**`DEFAULT_TARGET_TOKENS`** · `packages/memory-store/ts/repo_map/populate/split.ts:13` · constant · ×1 files · ×1 uses

```ts
export const DEFAULT_TARGET_TOKENS
```

**`EXPLORING_PASSES`** · `packages/memory-store/ts/repo_map/populate/populate.ts:70` · constant · ×1 files · ×2 uses

```ts
export const EXPLORING_PASSES: readonly PassName[]
```

The passes that run only with an exploration, in run order.

**`PassName`** · `packages/memory-store/ts/repo_map/populate/types.ts:54` · type · ×1 files · ×3 uses

```ts
export type PassName
```

One pass of a run: writing the notes of files or the overviews of directories, checking both against the source, or a search for findings about the code (workflows, decoupling) and its judges.

**`PopulateOptions`** · `packages/memory-store/ts/repo_map/populate/populate.ts:72-90` · interface · ×1 files · ×2 uses

```ts
export interface PopulateOptions
```

**`PreflightError`** · `packages/memory-store/ts/repo_map/populate/populate.ts:99` · class · ×1 files · ×1 uses

```ts
export class PreflightError extends Error
```

A usage or preflight problem, found before any work started.

**`SizedFile`** · `packages/memory-store/ts/repo_map/populate/types.ts:9-12` · interface · ×1 files · ×1 uses

```ts
export interface SizedFile
```

A file of the map with its Repomix token count; path repository-relative POSIX.

**`depthOf`** · `packages/memory-store/ts/repo_map/populate/overview-views.ts:43-45` · function · ×1 files · ×2 uses

```ts
export function depthOf(directoryPath: string): number
```

The number of segments of a directory path; the root "" is 0.

**`estimatedTokens`** · `packages/memory-store/ts/repo_map/populate/overview-views.ts:156-158` · function · ×1 files · ×1 uses

```ts
export function estimatedTokens(text: string): number
```

Pure: characters / 4, rounded up. An estimate: this code has no tokenizer and calls none.

**`groupDirectories`** · `packages/memory-store/ts/repo_map/populate/overview-views.ts:161-177` · function · ×1 files · ×1 uses

```ts
export function groupDirectories(directories: readonly SizedDirectory[], targetTokens: number): SizedDirectory[][]
```

Pure: consecutive runs of `directories` (sorted by path, code unit): a directory joins the open run unless the run is non-empty and adding it would exceed targetTokens.

**`measureTokens`** · `packages/memory-store/ts/repo_map/populate/measure.ts:81-101` · function · ×1 files · ×1 uses

```ts
export async function measureTokens(
  repositoryDir: string,
  candidatePaths: readonly string[],
  workDirectory: string,
): Promise<Measurement>
```

Runs Repomix over exactly `candidatePaths`; a candidate absent from the tree is `skipped`.

**`populate`** · `packages/memory-store/ts/repo_map/populate/populate.ts:128-145` · function · ×1 files · ×1 uses

```ts
export async function populate(options: PopulateOptions): Promise<PopulateResult>
```

**`readDirectoryViewTexts`** · `packages/memory-store/ts/repo_map/populate/overview-views.ts:140-153` · function · ×1 files · ×2 uses

```ts
export async function readDirectoryViewTexts(
  repositoryDir: string,
  directories: readonly string[],
): Promise<Map<string, string>>
```

The view text of each of `directories` as the map is now: path -> text.

**`writeGroupPack`** · `packages/memory-store/ts/repo_map/populate/pack.ts:56-66` · function · ×1 files · ×1 uses

```ts
export async function writeGroupPack(repositoryDir: string, paths: readonly string[], packDirectory: string): Promise<GroupPack>
```

Packs exactly `paths` into `packDirectory` (created).

**`wrongValue`** · `packages/memory-store/ts/repo_map/populate/report-block.ts:62-63` · constant · ×1 files · ×2 uses

```ts
export const wrongValue
```
