# `src/t3/mapping.ts`

Pure translation of fork records into contract shapes: session summaries, turn results and usage, harnesses, turn ids.

No I/O. toSessionSummary is the single place a thread becomes a SessionSummary and is called by getSession, list, fork and the event stream; turnResultOf is the single place a run becomes a TurnResult, for awaitTurn and turn.ended alike.

Consumes:
- Types from wireTypes.ts
- Provider turn and run attempt types from contextUsage.ts

Provides:
- toSessionSummary, toHarness, encodeTurnId/decodeTurnId, turnResultOf and run-state helpers, context reference helpers
- thinkingLevelOf: a model selection's thinking option as a contract level or null
- runTurnUsage: a run's TurnUsage summed over its provider turns' turnTokenUsage (provider turn -> runAttemptId -> attempt.runId)
- isAssistantTextNeeded / isUsageNeeded: which facts threadRuns.ts must load onto a run before turnResultOf maps it

Invariants:
- toSessionSummary throws EngineError unavailable when thread.worktreePath is null; workspace is worktreePath
- Session status is derived from runs only
- A summary's thinking is the selection option with id thinking; a value that is no contract level reads null
- turnResultOf throws for a completed run without its usage fact loaded (usage undefined)
- Turn usage is null unless the run has at least one provider turn and every one has usageStatus complete
- Contract inputTokens = fork inputTokens - cachedInputTokens - cacheCreationTokens; costUsd is always null

Facts:
- toHarness uses provider.instanceId as the HarnessId and provider.displayName as label
- otherUsage (counts beyond the main agent) is not read into TurnUsage

## Directory

- [`src/t3/`](../t3.md)

## Imports

- [`src/t3/contextUsage.ts`](contextUsage.ts.md)
- [`src/t3/wireTypes.ts`](wireTypes.ts.md)

## Imported by

- [`src/t3/checkpoints.ts`](checkpoints.ts.md)
- [`src/t3/engine.ts`](engine.ts.md)
- [`src/t3/events.ts`](events.ts.md)
- [`src/t3/modelSelection.ts`](modelSelection.ts.md)
- [`src/t3/nativeImport.ts`](nativeImport.ts.md)
- [`src/t3/sessionListing.ts`](sessionListing.ts.md)
- [`src/t3/threadRuns.ts`](threadRuns.ts.md)
- [`src/t3/transcriptItems.ts`](transcriptItems.ts.md)
- [`src/t3/turnControl.ts`](turnControl.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`toSessionSummary`](#interface-toSessionSummary) | function | ×6 | ×8 |  | `src/t3/mapping.ts:92-111` |
| [`encodeTurnId`](#interface-encodeTurnId) | function | ×4 | ×5 |  | `src/t3/mapping.ts:69-71` |
| [`mergeRunUpdate`](#interface-mergeRunUpdate) | function | ×2 | ×3 | `next` as a run event reports it, keeping the output `previous` already had. | `src/t3/mapping.ts:120-123` |
| [`toHarness`](#interface-toHarness) | function | ×2 | ×2 | A provider instance as a harness; the fork's model list carries no context window. | `src/t3/mapping.ts:210-217` |
| [`turnResultOf`](#interface-turnResultOf) | function | ×2 | ×2 | The result of a run that has ended, or `undefined` while it is still active. Throws for a run that… | `src/t3/mapping.ts:179-194` |
| [`T3RunWithFacts`](#interface-T3RunWithFacts) | type | ×1 | ×7 | A run with the facts its result depends on, each set where `isAssistantTextNeeded` / `isUsageNeeded` asked. | `src/t3/mapping.ts:64` |
| [`decodeTurnId`](#interface-decodeTurnId) | function | ×1 | ×1 | Rejects `not_found` for a string no `encodeTurnId` made. | `src/t3/mapping.ts:74-80` |
| [`isAssistantTextNeeded`](#interface-isAssistantTextNeeded) | function | ×1 | ×2 | Whether the run's result depends on `hasAssistantText` and the run does not carry it yet. | `src/t3/mapping.ts:126-129` |
| [`isRunActive`](#interface-isRunActive) | function | ×1 | ×4 | A run that holds the session: running, or queued to run by itself. | `src/t3/mapping.ts:83-85` |
| [`isRunEnded`](#interface-isRunEnded) | function | ×1 | ×1 | Whether the run has a result (`turnResultOf` answers one): it ended, or is held. | `src/t3/mapping.ts:171-173` |
| [`isRunHeld`](#interface-isRunHeld) | function | ×1 | ×1 | A queued run the fork keeps from starting until someone resumes or cancels the queue. | `src/t3/mapping.ts:88-90` |
| [`isUsageNeeded`](#interface-isUsageNeeded) | function | ×1 | ×2 | Whether the run completed and does not carry its usage yet. | `src/t3/mapping.ts:132-134` |
| [`runTurnUsage`](#interface-runTurnUsage) | function | ×1 | ×1 | The usage of run `runId` summed over its provider turns; `null` without complete counts for each of them. | `src/t3/mapping.ts:137-146` |
| [`thinkingLevelOf`](#interface-thinkingLevelOf) | function | ×1 | ×1 | The selection's thinking option when it holds one of the contract's levels, else `null`. | `src/t3/mapping.ts:114-117` |
| [`withContextReferences`](#interface-withContextReferences) | function | ×1 | ×1 | The message text referencing one record per block, and those records; rejects what the fork would drop. | `src/t3/mapping.ts:250-263` |
| [`withoutContextReferences`](#interface-withoutContextReferences) | function | ×1 | ×1 | The text as it was sent, without the references `withContextReferences` appended. | `src/t3/mapping.ts:266-268` |
| [`RunReference`](#interface-RunReference) | type | ×0 | ×0 |  | `src/t3/mapping.ts:67` |

<a id="interface-toSessionSummary"></a>

**`toSessionSummary`** · `src/t3/mapping.ts:92-111` · function · ×6 files · ×8 uses

```ts
export function toSessionSummary({ thread, runs }: T3ThreadProjection): SessionSummary
```

<a id="interface-encodeTurnId"></a>

**`encodeTurnId`** · `src/t3/mapping.ts:69-71` · function · ×4 files · ×5 uses

```ts
export function encodeTurnId(run: RunReference): TurnId
```

<a id="interface-mergeRunUpdate"></a>

**`mergeRunUpdate`** · `src/t3/mapping.ts:120-123` · function · ×2 files · ×3 uses

```ts
export function mergeRunUpdate(previous: T3Run | undefined, next: T3RunWithFacts): T3RunWithFacts
```

`next` as a run event reports it, keeping the output `previous` already had.

<a id="interface-toHarness"></a>

**`toHarness`** · `src/t3/mapping.ts:210-217` · function · ×2 files · ×2 uses

```ts
export function toHarness(provider: T3Provider, capabilities: ReadonlySet<Capability>): Harness
```

A provider instance as a harness; the fork's model list carries no context window.

<a id="interface-turnResultOf"></a>

**`turnResultOf`** · `src/t3/mapping.ts:179-194` · function · ×2 files · ×2 uses

```ts
export function turnResultOf(run: T3RunWithFacts): TurnResult | undefined
```

The result of a run that has ended, or `undefined` while it is still active.
Throws for a run that `isAssistantTextNeeded` or `isUsageNeeded` and does not carry that fact.

<a id="interface-T3RunWithFacts"></a>

**`T3RunWithFacts`** · `src/t3/mapping.ts:64` · type · ×1 files · ×7 uses

```ts
export type T3RunWithFacts
```

A run with the facts its result depends on, each set where `isAssistantTextNeeded` / `isUsageNeeded` asked.

<a id="interface-decodeTurnId"></a>

**`decodeTurnId`** · `src/t3/mapping.ts:74-80` · function · ×1 files · ×1 uses

```ts
export function decodeTurnId(turn: TurnId): RunReference
```

Rejects `not_found` for a string no `encodeTurnId` made.

<a id="interface-isAssistantTextNeeded"></a>

**`isAssistantTextNeeded`** · `src/t3/mapping.ts:126-129` · function · ×1 files · ×2 uses

```ts
export function isAssistantTextNeeded(run: T3RunWithFacts): boolean
```

Whether the run's result depends on `hasAssistantText` and the run does not carry it yet.

<a id="interface-isRunActive"></a>

**`isRunActive`** · `src/t3/mapping.ts:83-85` · function · ×1 files · ×4 uses

```ts
export function isRunActive(run: T3Run): boolean
```

A run that holds the session: running, or queued to run by itself.

<a id="interface-isRunEnded"></a>

**`isRunEnded`** · `src/t3/mapping.ts:171-173` · function · ×1 files · ×1 uses

```ts
export function isRunEnded(run: T3Run): boolean
```

Whether the run has a result (`turnResultOf` answers one): it ended, or is held.

<a id="interface-isRunHeld"></a>

**`isRunHeld`** · `src/t3/mapping.ts:88-90` · function · ×1 files · ×1 uses

```ts
export function isRunHeld(run: T3Run): boolean
```

A queued run the fork keeps from starting until someone resumes or cancels the queue.

<a id="interface-isUsageNeeded"></a>

**`isUsageNeeded`** · `src/t3/mapping.ts:132-134` · function · ×1 files · ×2 uses

```ts
export function isUsageNeeded(run: T3RunWithFacts): boolean
```

Whether the run completed and does not carry its usage yet.

<a id="interface-runTurnUsage"></a>

**`runTurnUsage`** · `src/t3/mapping.ts:137-146` · function · ×1 files · ×1 uses

```ts
export function runTurnUsage(records: Pick<T3UsageRecords, "providerTurns" | "attempts">, runId: string): TurnUsage | null
```

The usage of run `runId` summed over its provider turns; `null` without complete counts for each of them.

<a id="interface-thinkingLevelOf"></a>

**`thinkingLevelOf`** · `src/t3/mapping.ts:114-117` · function · ×1 files · ×1 uses

```ts
export function thinkingLevelOf(selection: T3ModelSelection): ThinkingLevel | null
```

The selection's thinking option when it holds one of the contract's levels, else `null`.

<a id="interface-withContextReferences"></a>

**`withContextReferences`** · `src/t3/mapping.ts:250-263` · function · ×1 files · ×1 uses

```ts
export function withContextReferences(
  text: string,
  blocks: readonly ContextBlock[],
): { text: string; context: T3MessageContext }
```

The message text referencing one record per block, and those records; rejects what the fork would drop.

<a id="interface-withoutContextReferences"></a>

**`withoutContextReferences`** · `src/t3/mapping.ts:266-268` · function · ×1 files · ×1 uses

```ts
export function withoutContextReferences(text: string): string
```

The text as it was sent, without the references `withContextReferences` appended.

<a id="interface-RunReference"></a>

**`RunReference`** · `src/t3/mapping.ts:67` · type · ×0 files · ×0 uses

```ts
export type RunReference
```
