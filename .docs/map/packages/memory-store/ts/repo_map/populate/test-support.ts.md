# `packages/memory-store/ts/repo_map/populate/test-support.ts`

Test helpers that play the agent factory and Repomix, and the agents that write and check a map.

Tests of `repo-map populate`, its checks and its exploration need agents that answer at once and without a model. Both commands are answered inside the test's process, which spares a process per call.

Consumes:
- The call contract of the factory command: `scouts.start` and `scouts.get`, params on stdin, JSON on stdout
- The options and output of Repomix that populate relies on: the token count tree and the pack
- The library functions that write notes and overviews

Provides:
- A played factory command whose answers the test chooses per call, and a played Repomix counting 100 tokens per file
- Ready-made replies, verdicts and reports, and players that write notes and overviews except omitted ones

Invariants:
- The caller runs the cleanup of the module-map test helpers, which ends the played commands

Facts:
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
| [`FactoryCall`](#interface-FactoryCall) | interface | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/populate/test-support.ts:15-18` |
| [`FactoryReply`](#interface-FactoryReply) | interface | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/populate/test-support.ts:20-23` |
| [`ScoutParams`](#interface-ScoutParams) | interface | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/populate/test-support.ts:9-13` |
| [`blockReport`](#interface-blockReport) | function | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/populate/test-support.ts:130-132` |
| [`finishedScoutReply`](#interface-finishedScoutReply) | function | ×0 | ×0 | `scoutChanges` replace parts of the finished scout. | `packages/memory-store/ts/repo_map/populate/test-support.ts:68-71` |
| [`hashedFilesOf`](#interface-hashedFilesOf) | function | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/populate/test-support.ts:85-89` |
| [`holdingVerdict`](#interface-holdingVerdict) | function | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/populate/test-support.ts:126-128` |
| [`isCheckScout`](#interface-isCheckScout) | function | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/populate/test-support.ts:116-118` |
| [`isRetry`](#interface-isRetry) | function | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/populate/test-support.ts:81-83` |
| [`listedItemsOf`](#interface-listedItemsOf) | function | ×0 | ×0 | The list the task opens with. | `packages/memory-store/ts/repo_map/populate/test-support.ts:121-124` |
| [`partPathsOf`](#interface-partPathsOf) | function | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/populate/test-support.ts:77-79` |
| [`playFactory`](#interface-playFactory) | function | ×0 | ×0 | Play a `factory` command at `scriptPath` that answers each `scouts.start` with `replyToStart` and each `scouts.get`… | `packages/memory-store/ts/repo_map/populate/test-support.ts:29-42` |
| [`playRepomix`](#interface-playRepomix) | function | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/populate/test-support.ts:44-52` |
| [`runningScoutReply`](#interface-runningScoutReply) | function | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/populate/test-support.ts:73-75` |
| [`writeExecutable`](#interface-writeExecutable) | function | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/populate/test-support.ts:62-65` |
| [`writeScoutNotes`](#interface-writeScoutNotes) | function | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/populate/test-support.ts:91-97` |
| [`writeScoutOverview`](#interface-writeScoutOverview) | function | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/populate/test-support.ts:107-114` |
| [`writeScoutOverviews`](#interface-writeScoutOverviews) | function | ×0 | ×0 | `omitted` names the root "". | `packages/memory-store/ts/repo_map/populate/test-support.ts:100-105` |

<a id="interface-FactoryCall"></a>

**`FactoryCall`** · `packages/memory-store/ts/repo_map/populate/test-support.ts:15-18` · interface · ×0 files · ×0 uses

```ts
export interface FactoryCall
```

<a id="interface-FactoryReply"></a>

**`FactoryReply`** · `packages/memory-store/ts/repo_map/populate/test-support.ts:20-23` · interface · ×0 files · ×0 uses

```ts
export interface FactoryReply
```

<a id="interface-ScoutParams"></a>

**`ScoutParams`** · `packages/memory-store/ts/repo_map/populate/test-support.ts:9-13` · interface · ×0 files · ×0 uses

```ts
export interface ScoutParams
```

<a id="interface-blockReport"></a>

**`blockReport`** · `packages/memory-store/ts/repo_map/populate/test-support.ts:130-132` · function · ×0 files · ×0 uses

```ts
export function blockReport(content: Record<string, unknown>): string
```

<a id="interface-finishedScoutReply"></a>

**`finishedScoutReply`** · `packages/memory-store/ts/repo_map/populate/test-support.ts:68-71` · function · ×0 files · ×0 uses

```ts
export function finishedScoutReply(scoutChanges: Record<string, unknown> = {}): FactoryReply
```

`scoutChanges` replace parts of the finished scout.

<a id="interface-hashedFilesOf"></a>

**`hashedFilesOf`** · `packages/memory-store/ts/repo_map/populate/test-support.ts:85-89` · function · ×0 files · ×0 uses

```ts
export function hashedFilesOf(params: ScoutParams): [path: string, contentHash: string][]
```

<a id="interface-holdingVerdict"></a>

**`holdingVerdict`** · `packages/memory-store/ts/repo_map/populate/test-support.ts:126-128` · function · ×0 files · ×0 uses

```ts
export function holdingVerdict(path: string): Record<string, unknown>
```

<a id="interface-isCheckScout"></a>

**`isCheckScout`** · `packages/memory-store/ts/repo_map/populate/test-support.ts:116-118` · function · ×0 files · ×0 uses

```ts
export function isCheckScout(params: ScoutParams): boolean
```

<a id="interface-isRetry"></a>

**`isRetry`** · `packages/memory-store/ts/repo_map/populate/test-support.ts:81-83` · function · ×0 files · ×0 uses

```ts
export function isRetry(params: ScoutParams): boolean
```

<a id="interface-listedItemsOf"></a>

**`listedItemsOf`** · `packages/memory-store/ts/repo_map/populate/test-support.ts:121-124` · function · ×0 files · ×0 uses

```ts
export function listedItemsOf(params: ScoutParams): string[]
```

The list the task opens with.

<a id="interface-partPathsOf"></a>

**`partPathsOf`** · `packages/memory-store/ts/repo_map/populate/test-support.ts:77-79` · function · ×0 files · ×0 uses

```ts
export function partPathsOf(params: ScoutParams): string[]
```

<a id="interface-playFactory"></a>

**`playFactory`** · `packages/memory-store/ts/repo_map/populate/test-support.ts:29-42` · function · ×0 files · ×0 uses

```ts
export function playFactory(
  scriptPath: string,
  replyToStart: (call: FactoryCall) => Promise<FactoryReply>,
  replyToWait: (scoutId: string) => Promise<FactoryReply> = refuseWait,
): void
```

Play a `factory` command at `scriptPath` that answers each `scouts.start` with `replyToStart` and each `scouts.get`
with `replyToWait`; a rejected reply fails the call, and so does every wait without `replyToWait`.

<a id="interface-playRepomix"></a>

**`playRepomix`** · `packages/memory-store/ts/repo_map/populate/test-support.ts:44-52` · function · ×0 files · ×0 uses

```ts
export function playRepomix(scriptPath: string): void
```

<a id="interface-runningScoutReply"></a>

**`runningScoutReply`** · `packages/memory-store/ts/repo_map/populate/test-support.ts:73-75` · function · ×0 files · ×0 uses

```ts
export function runningScoutReply(scoutId: string): FactoryReply
```

<a id="interface-writeExecutable"></a>

**`writeExecutable`** · `packages/memory-store/ts/repo_map/populate/test-support.ts:62-65` · function · ×0 files · ×0 uses

```ts
export function writeExecutable(path: string, script: string): void
```

<a id="interface-writeScoutNotes"></a>

**`writeScoutNotes`** · `packages/memory-store/ts/repo_map/populate/test-support.ts:91-97` · function · ×0 files · ×0 uses

```ts
export async function writeScoutNotes(params: ScoutParams, omitted: ReadonlySet<string>): Promise<void>
```

<a id="interface-writeScoutOverview"></a>

**`writeScoutOverview`** · `packages/memory-store/ts/repo_map/populate/test-support.ts:107-114` · function · ×0 files · ×0 uses

```ts
export async function writeScoutOverview(repositoryDir: string, directory: string, summary: string): Promise<void>
```

<a id="interface-writeScoutOverviews"></a>

**`writeScoutOverviews`** · `packages/memory-store/ts/repo_map/populate/test-support.ts:100-105` · function · ×0 files · ×0 uses

```ts
export async function writeScoutOverviews(params: ScoutParams, omitted: ReadonlySet<string>): Promise<void>
```

`omitted` names the root "".
