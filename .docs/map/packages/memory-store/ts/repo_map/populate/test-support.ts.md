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
| [`FactoryCall`](#interface-FactoryCall) | interface | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/populate/test-support.ts:26-29` |
| [`FactoryReply`](#interface-FactoryReply) | interface | ×0 | ×0 | What the fake command prints as JSON, and its exit code. | `packages/memory-store/ts/repo_map/populate/test-support.ts:32-35` |
| [`ScoutParams`](#interface-ScoutParams) | interface | ×0 | ×0 | The params of `scouts.start` as the fake command got them on stdin. | `packages/memory-store/ts/repo_map/populate/test-support.ts:19-24` |
| [`blockReport`](#interface-blockReport) | function | ×0 | ×0 | A scout's report holding `content` as its JSON block. | `packages/memory-store/ts/repo_map/populate/test-support.ts:149-151` |
| [`finishedScoutReply`](#interface-finishedScoutReply) | function | ×0 | ×0 | The reply of a scout that ended in state done; `scoutChanges` replace parts of the scout. | `packages/memory-store/ts/repo_map/populate/test-support.ts:81-84` |
| [`hashedFilesOf`](#interface-hashedFilesOf) | function | ×0 | ×0 | The [path, content hash] pairs of the header a notes scout reads in its first part file. | `packages/memory-store/ts/repo_map/populate/test-support.ts:100-104` |
| [`holdingVerdict`](#interface-holdingVerdict) | function | ×0 | ×0 | A check scout's verdict on a page it found nothing wrong with. | `packages/memory-store/ts/repo_map/populate/test-support.ts:144-146` |
| [`isCheckScout`](#interface-isCheckScout) | function | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/populate/test-support.ts:133-135` |
| [`isRetry`](#interface-isRetry) | function | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/populate/test-support.ts:95-97` |
| [`listedItemsOf`](#interface-listedItemsOf) | function | ×0 | ×0 | The list the concern opens with: pages to check, folders to examine or findings to judge. | `packages/memory-store/ts/repo_map/populate/test-support.ts:138-141` |
| [`partPathsOf`](#interface-partPathsOf) | function | ×0 | ×0 | The part files the concern names, in order. | `packages/memory-store/ts/repo_map/populate/test-support.ts:91-93` |
| [`playFactory`](#interface-playFactory) | function | ×0 | ×0 | Play a `factory` command at `scriptPath` that answers each `scouts.start` with `replyToStart` and each `scouts.get`… | `packages/memory-store/ts/repo_map/populate/test-support.ts:41-54` |
| [`playRepomix`](#interface-playRepomix) | function | ×0 | ×0 | Play a `repomix` command at `scriptPath`: a token count tree of 100 tokens per file, or a pack of the files. | `packages/memory-store/ts/repo_map/populate/test-support.ts:57-65` |
| [`runningScoutReply`](#interface-runningScoutReply) | function | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/populate/test-support.ts:86-88` |
| [`writeExecutable`](#interface-writeExecutable) | function | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/populate/test-support.ts:75-78` |
| [`writeScoutNotes`](#interface-writeScoutNotes) | function | ×0 | ×0 | Play a notes scout: a note for each file of its pack but the `omitted` ones. | `packages/memory-store/ts/repo_map/populate/test-support.ts:107-113` |
| [`writeScoutOverview`](#interface-writeScoutOverview) | function | ×0 | ×0 | Write the overview of `directory` as a fake scout, over whatever it has now. | `packages/memory-store/ts/repo_map/populate/test-support.ts:124-131` |
| [`writeScoutOverviews`](#interface-writeScoutOverviews) | function | ×0 | ×0 | Play an overviews scout: a structured overview for each directory of `writes` but the `omitted` ones (the root as ""). | `packages/memory-store/ts/repo_map/populate/test-support.ts:116-121` |

<a id="interface-FactoryCall"></a>

**`FactoryCall`** · `packages/memory-store/ts/repo_map/populate/test-support.ts:26-29` · interface · ×0 files · ×0 uses

```ts
export interface FactoryCall
```

<a id="interface-FactoryReply"></a>

**`FactoryReply`** · `packages/memory-store/ts/repo_map/populate/test-support.ts:32-35` · interface · ×0 files · ×0 uses

```ts
export interface FactoryReply
```

What the fake command prints as JSON, and its exit code.

<a id="interface-ScoutParams"></a>

**`ScoutParams`** · `packages/memory-store/ts/repo_map/populate/test-support.ts:19-24` · interface · ×0 files · ×0 uses

```ts
export interface ScoutParams
```

The params of `scouts.start` as the fake command got them on stdin.

<a id="interface-blockReport"></a>

**`blockReport`** · `packages/memory-store/ts/repo_map/populate/test-support.ts:149-151` · function · ×0 files · ×0 uses

```ts
export function blockReport(content: Record<string, unknown>): string
```

A scout's report holding `content` as its JSON block.

<a id="interface-finishedScoutReply"></a>

**`finishedScoutReply`** · `packages/memory-store/ts/repo_map/populate/test-support.ts:81-84` · function · ×0 files · ×0 uses

```ts
export function finishedScoutReply(scoutChanges: Record<string, unknown> = {}): FactoryReply
```

The reply of a scout that ended in state done; `scoutChanges` replace parts of the scout.

<a id="interface-hashedFilesOf"></a>

**`hashedFilesOf`** · `packages/memory-store/ts/repo_map/populate/test-support.ts:100-104` · function · ×0 files · ×0 uses

```ts
export function hashedFilesOf(params: ScoutParams): [path: string, contentHash: string][]
```

The [path, content hash] pairs of the header a notes scout reads in its first part file.

<a id="interface-holdingVerdict"></a>

**`holdingVerdict`** · `packages/memory-store/ts/repo_map/populate/test-support.ts:144-146` · function · ×0 files · ×0 uses

```ts
export function holdingVerdict(path: string): Record<string, unknown>
```

A check scout's verdict on a page it found nothing wrong with.

<a id="interface-isCheckScout"></a>

**`isCheckScout`** · `packages/memory-store/ts/repo_map/populate/test-support.ts:133-135` · function · ×0 files · ×0 uses

```ts
export function isCheckScout(params: ScoutParams): boolean
```

<a id="interface-isRetry"></a>

**`isRetry`** · `packages/memory-store/ts/repo_map/populate/test-support.ts:95-97` · function · ×0 files · ×0 uses

```ts
export function isRetry(params: ScoutParams): boolean
```

<a id="interface-listedItemsOf"></a>

**`listedItemsOf`** · `packages/memory-store/ts/repo_map/populate/test-support.ts:138-141` · function · ×0 files · ×0 uses

```ts
export function listedItemsOf(params: ScoutParams): string[]
```

The list the concern opens with: pages to check, folders to examine or findings to judge.

<a id="interface-partPathsOf"></a>

**`partPathsOf`** · `packages/memory-store/ts/repo_map/populate/test-support.ts:91-93` · function · ×0 files · ×0 uses

```ts
export function partPathsOf(params: ScoutParams): string[]
```

The part files the concern names, in order.

<a id="interface-playFactory"></a>

**`playFactory`** · `packages/memory-store/ts/repo_map/populate/test-support.ts:41-54` · function · ×0 files · ×0 uses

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

**`playRepomix`** · `packages/memory-store/ts/repo_map/populate/test-support.ts:57-65` · function · ×0 files · ×0 uses

```ts
export function playRepomix(scriptPath: string): void
```

Play a `repomix` command at `scriptPath`: a token count tree of 100 tokens per file, or a pack of the files.

<a id="interface-runningScoutReply"></a>

**`runningScoutReply`** · `packages/memory-store/ts/repo_map/populate/test-support.ts:86-88` · function · ×0 files · ×0 uses

```ts
export function runningScoutReply(scoutId: string): FactoryReply
```

<a id="interface-writeExecutable"></a>

**`writeExecutable`** · `packages/memory-store/ts/repo_map/populate/test-support.ts:75-78` · function · ×0 files · ×0 uses

```ts
export function writeExecutable(path: string, script: string): void
```

<a id="interface-writeScoutNotes"></a>

**`writeScoutNotes`** · `packages/memory-store/ts/repo_map/populate/test-support.ts:107-113` · function · ×0 files · ×0 uses

```ts
export async function writeScoutNotes(params: ScoutParams, omitted: ReadonlySet<string>): Promise<void>
```

Play a notes scout: a note for each file of its pack but the `omitted` ones.

<a id="interface-writeScoutOverview"></a>

**`writeScoutOverview`** · `packages/memory-store/ts/repo_map/populate/test-support.ts:124-131` · function · ×0 files · ×0 uses

```ts
export async function writeScoutOverview(repositoryDir: string, directory: string, summary: string): Promise<void>
```

Write the overview of `directory` as a fake scout, over whatever it has now.

<a id="interface-writeScoutOverviews"></a>

**`writeScoutOverviews`** · `packages/memory-store/ts/repo_map/populate/test-support.ts:116-121` · function · ×0 files · ×0 uses

```ts
export async function writeScoutOverviews(params: ScoutParams, omitted: ReadonlySet<string>): Promise<void>
```

Play an overviews scout: a structured overview for each directory of `writes` but the `omitted` ones (the root as "").
