# `packages/memory-store/ts/repo_map/populate/test-support.ts`

Test helpers that play the agent factory and Repomix, and the agents that write and check a map.

Tests of `repo-map populate`, its checks and its exploration need agents that answer at once and without a model. Both commands are answered inside the test's process, which spares a process per call.

Consumes:
- The call contract of the factory command: `scouts.start` and `scouts.get`, params on stdin, JSON on stdout, and the listing of `scouts.start`'s params
- The options and output of Repomix that populate relies on: the token count tree and the pack
- The library functions that write notes and overviews

Provides:
- A played factory command whose answers the test chooses per call, and a played Repomix counting 100 tokens per file
- Ready-made replies, verdicts, typed answers and JSON-block reports, and players that write notes and overviews except omitted ones

Invariants:
- The caller runs the cleanup of the module-map test helpers, which ends the played commands

Facts:
- The played factory answers the listing itself, naming the param `answer`, so the code under test takes it for one with typed answers and the test's replies are not told of listings
- The helpers recognise requests by their wording and paths (`Check these`, `-retry/`, `part-<n>.txt`, the first list): rewording a request can break tests
- A call fails when its reply is rejected, and a wait fails when the test gave no answer for waits
- Both commands run as real processes in scout-rounds.test.ts (factory), measure.test.ts and pack.test.ts (Repomix) and the full run of populate.test.ts
- A scout played in the test's process shares module state with the code under test; a test about reading what another process wrote needs a script of its own

## Directory

- [`packages/memory-store/ts/repo_map/populate/`](../populate.md)

## Imports

- [`packages/memory-store/ts/repo_map/index.ts`](../index.ts.md)
- [`packages/memory-store/ts/repo_map/module-map/test-support.ts`](../module-map/test-support.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FactoryCall`](#interface-FactoryCall) | interface | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/populate/test-support.ts:20-23` |
| [`FactoryReply`](#interface-FactoryReply) | interface | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/populate/test-support.ts:25-28` |
| [`START_LISTING`](#interface-START_LISTING) | constant | ×0 | ×0 | What `factory actions scouts.start --json` prints, as far as the scout engine reads it. | `packages/memory-store/ts/repo_map/populate/test-support.ts:8` |
| [`ScoutParams`](#interface-ScoutParams) | interface | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/populate/test-support.ts:12-18` |
| [`blockReport`](#interface-blockReport) | function | ×0 | ×0 | The report of a scout that was asked for a JSON block, holding `content`. | `packages/memory-store/ts/repo_map/populate/test-support.ts:142-144` |
| [`finishedScoutReply`](#interface-finishedScoutReply) | function | ×0 | ×0 | `scoutChanges` replace parts of the finished scout. | `packages/memory-store/ts/repo_map/populate/test-support.ts:74-77` |
| [`hashedFilesOf`](#interface-hashedFilesOf) | function | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/populate/test-support.ts:91-95` |
| [`holdingVerdict`](#interface-holdingVerdict) | function | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/populate/test-support.ts:132-134` |
| [`isCheckScout`](#interface-isCheckScout) | function | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/populate/test-support.ts:122-124` |
| [`isRetry`](#interface-isRetry) | function | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/populate/test-support.ts:87-89` |
| [`listedItemsOf`](#interface-listedItemsOf) | function | ×0 | ×0 | The list the task opens with. | `packages/memory-store/ts/repo_map/populate/test-support.ts:127-130` |
| [`partPathsOf`](#interface-partPathsOf) | function | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/populate/test-support.ts:83-85` |
| [`playFactory`](#interface-playFactory) | function | ×0 | ×0 | Play a `factory` command at `scriptPath` that answers each `scouts.start` with `replyToStart` and each `scouts.get`… | `packages/memory-store/ts/repo_map/populate/test-support.ts:34-48` |
| [`playRepomix`](#interface-playRepomix) | function | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/populate/test-support.ts:50-58` |
| [`runningScoutReply`](#interface-runningScoutReply) | function | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/populate/test-support.ts:79-81` |
| [`typedAnswer`](#interface-typedAnswer) | function | ×0 | ×0 | What a scout that was asked for a typed answer leaves: a report without a JSON block, and `answer`. | `packages/memory-store/ts/repo_map/populate/test-support.ts:137-139` |
| [`writeExecutable`](#interface-writeExecutable) | function | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/populate/test-support.ts:68-71` |
| [`writeScoutNotes`](#interface-writeScoutNotes) | function | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/populate/test-support.ts:97-103` |
| [`writeScoutOverview`](#interface-writeScoutOverview) | function | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/populate/test-support.ts:113-120` |
| [`writeScoutOverviews`](#interface-writeScoutOverviews) | function | ×0 | ×0 | `omitted` names the root "". | `packages/memory-store/ts/repo_map/populate/test-support.ts:106-111` |

<a id="interface-FactoryCall"></a>

**`FactoryCall`** · `packages/memory-store/ts/repo_map/populate/test-support.ts:20-23` · interface · ×0 files · ×0 uses

```ts
export interface FactoryCall
```

<a id="interface-FactoryReply"></a>

**`FactoryReply`** · `packages/memory-store/ts/repo_map/populate/test-support.ts:25-28` · interface · ×0 files · ×0 uses

```ts
export interface FactoryReply
```

<a id="interface-START_LISTING"></a>

**`START_LISTING`** · `packages/memory-store/ts/repo_map/populate/test-support.ts:8` · constant · ×0 files · ×0 uses

```ts
export const START_LISTING
```

What `factory actions scouts.start --json` prints, as far as the scout engine reads it.

<a id="interface-ScoutParams"></a>

**`ScoutParams`** · `packages/memory-store/ts/repo_map/populate/test-support.ts:12-18` · interface · ×0 files · ×0 uses

```ts
export interface ScoutParams
```

<a id="interface-blockReport"></a>

**`blockReport`** · `packages/memory-store/ts/repo_map/populate/test-support.ts:142-144` · function · ×0 files · ×0 uses

```ts
export function blockReport(content: Record<string, unknown>): string
```

The report of a scout that was asked for a JSON block, holding `content`.

<a id="interface-finishedScoutReply"></a>

**`finishedScoutReply`** · `packages/memory-store/ts/repo_map/populate/test-support.ts:74-77` · function · ×0 files · ×0 uses

```ts
export function finishedScoutReply(scoutChanges: Record<string, unknown> = {}): FactoryReply
```

`scoutChanges` replace parts of the finished scout.

<a id="interface-hashedFilesOf"></a>

**`hashedFilesOf`** · `packages/memory-store/ts/repo_map/populate/test-support.ts:91-95` · function · ×0 files · ×0 uses

```ts
export function hashedFilesOf(params: ScoutParams): [path: string, contentHash: string][]
```

<a id="interface-holdingVerdict"></a>

**`holdingVerdict`** · `packages/memory-store/ts/repo_map/populate/test-support.ts:132-134` · function · ×0 files · ×0 uses

```ts
export function holdingVerdict(path: string): Record<string, unknown>
```

<a id="interface-isCheckScout"></a>

**`isCheckScout`** · `packages/memory-store/ts/repo_map/populate/test-support.ts:122-124` · function · ×0 files · ×0 uses

```ts
export function isCheckScout(params: ScoutParams): boolean
```

<a id="interface-isRetry"></a>

**`isRetry`** · `packages/memory-store/ts/repo_map/populate/test-support.ts:87-89` · function · ×0 files · ×0 uses

```ts
export function isRetry(params: ScoutParams): boolean
```

<a id="interface-listedItemsOf"></a>

**`listedItemsOf`** · `packages/memory-store/ts/repo_map/populate/test-support.ts:127-130` · function · ×0 files · ×0 uses

```ts
export function listedItemsOf(params: ScoutParams): string[]
```

The list the task opens with.

<a id="interface-partPathsOf"></a>

**`partPathsOf`** · `packages/memory-store/ts/repo_map/populate/test-support.ts:83-85` · function · ×0 files · ×0 uses

```ts
export function partPathsOf(params: ScoutParams): string[]
```

<a id="interface-playFactory"></a>

**`playFactory`** · `packages/memory-store/ts/repo_map/populate/test-support.ts:34-48` · function · ×0 files · ×0 uses

```ts
export function playFactory(
  scriptPath: string,
  replyToStart: (call: FactoryCall) => Promise<FactoryReply>,
  replyToWait: (scoutId: string) => Promise<FactoryReply> = refuseWait,
): void
```

Play a `factory` command at `scriptPath` that answers each `scouts.start` with `replyToStart` and each `scouts.get`
with `replyToWait`; a rejected reply fails the call, and so does every wait without `replyToWait`. Listings are not told.

<a id="interface-playRepomix"></a>

**`playRepomix`** · `packages/memory-store/ts/repo_map/populate/test-support.ts:50-58` · function · ×0 files · ×0 uses

```ts
export function playRepomix(scriptPath: string): void
```

<a id="interface-runningScoutReply"></a>

**`runningScoutReply`** · `packages/memory-store/ts/repo_map/populate/test-support.ts:79-81` · function · ×0 files · ×0 uses

```ts
export function runningScoutReply(scoutId: string): FactoryReply
```

<a id="interface-typedAnswer"></a>

**`typedAnswer`** · `packages/memory-store/ts/repo_map/populate/test-support.ts:137-139` · function · ×0 files · ×0 uses

```ts
export function typedAnswer(answer: Record<string, unknown>): { report: string; answer: Record<string, unknown> }
```

What a scout that was asked for a typed answer leaves: a report without a JSON block, and `answer`.

<a id="interface-writeExecutable"></a>

**`writeExecutable`** · `packages/memory-store/ts/repo_map/populate/test-support.ts:68-71` · function · ×0 files · ×0 uses

```ts
export function writeExecutable(path: string, script: string): void
```

<a id="interface-writeScoutNotes"></a>

**`writeScoutNotes`** · `packages/memory-store/ts/repo_map/populate/test-support.ts:97-103` · function · ×0 files · ×0 uses

```ts
export async function writeScoutNotes(params: ScoutParams, omitted: ReadonlySet<string>): Promise<void>
```

<a id="interface-writeScoutOverview"></a>

**`writeScoutOverview`** · `packages/memory-store/ts/repo_map/populate/test-support.ts:113-120` · function · ×0 files · ×0 uses

```ts
export async function writeScoutOverview(repositoryDir: string, directory: string, summary: string): Promise<void>
```

<a id="interface-writeScoutOverviews"></a>

**`writeScoutOverviews`** · `packages/memory-store/ts/repo_map/populate/test-support.ts:106-111` · function · ×0 files · ×0 uses

```ts
export async function writeScoutOverviews(params: ScoutParams, omitted: ReadonlySet<string>): Promise<void>
```

`omitted` names the root "".
