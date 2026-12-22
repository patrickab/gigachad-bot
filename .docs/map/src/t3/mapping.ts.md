# `src/t3/mapping.ts`

Pure translation of fork records into contract shapes: session summaries, turn results and usage, harnesses, turn ids.

No I/O. toSessionSummary is the single place a thread becomes a SessionSummary and is called by getSession, list, fork and the event stream; turnResultOf is the single place a run becomes a TurnResult, for awaitTurn, turn.ended and the run hooks' RunEnd alike.

Consumes:
- Types from wireTypes.ts
- Provider turn and run attempt types from contextUsage.ts

Provides:
- toSessionSummary, toHarness, encodeTurnId/decodeTurnId, turnResultOf and run-state helpers, context reference helpers
- thinkingLevelOf: a model selection's thinking option as a contract level or null
- runTurnUsage: a run's TurnUsage summed over its provider turns' turnTokenUsage (provider turn -> runAttemptId -> attempt.runId)
- liveRunUsage: an active run's TurnUsage so far from its provider turns' live tokenUsage, for RunUsage.run
- isAssistantTextNeeded / isUsageNeeded: which facts threadRuns.ts must load onto a run before turnResultOf maps it

Invariants:
- toSessionSummary throws EngineError unavailable when thread.worktreePath is null; workspace is worktreePath
- Session status is derived from runs only
- A summary's thinking is the selection option with id thinking; a value that is no contract level reads null
- turnResultOf throws for a completed run without its usage fact loaded (usage undefined)
- Turn usage is null unless the run has at least one provider turn and every one has usageStatus complete
- Contract inputTokens = fork inputTokens - cachedInputTokens - cacheCreationTokens; costUsd is always null
- liveRunUsage sums each provider turn's latest live counts (latest model message only, not cumulative across messages); cacheWriteTokens is 0 and cache writes stay in inputTokens; a provider turn without tokenUsage counts 0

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
- [`src/t3/pendingMessages.ts`](pendingMessages.ts.md)
- [`src/t3/removeTurn.ts`](removeTurn.ts.md)
- [`src/t3/runHooks.ts`](runHooks.ts.md)
- [`src/t3/sessionListing.ts`](sessionListing.ts.md)
- [`src/t3/statusItems.ts`](statusItems.ts.md)
- [`src/t3/threadRuns.ts`](threadRuns.ts.md)
- [`src/t3/transcriptItems.ts`](transcriptItems.ts.md)
- [`src/t3/turnControl.ts`](turnControl.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`encodeTurnId`](#interface-encodeTurnId) | function | ×7 | ×11 |  | `src/t3/mapping.ts:89-91` |
| [`projectionSummary`](#interface-projectionSummary) | function | ×5 | ×6 |  | `src/t3/mapping.ts:115-117` |
| [`isRunActive`](#interface-isRunActive) | function | ×3 | ×8 | A run that holds the session: running, or queued to run by itself. | `src/t3/mapping.ts:103-105` |
| [`turnResultOf`](#interface-turnResultOf) | function | ×3 | ×3 | The result of a run that has ended, or `undefined` while it is still active. Throws for a run that… | `src/t3/mapping.ts:260-275` |
| [`T3RunWithFacts`](#interface-T3RunWithFacts) | type | ×2 | ×8 | A run with the facts its result depends on, each set where `isAssistantTextNeeded` / `isUsageNeeded` asked. | `src/t3/mapping.ts:84` |
| [`decodeTurnId`](#interface-decodeTurnId) | function | ×2 | ×2 | Rejects `not_found` for a string no `encodeTurnId` made. | `src/t3/mapping.ts:94-100` |
| [`isRunEnded`](#interface-isRunEnded) | function | ×2 | ×3 | Whether the run has a result (`turnResultOf` answers one): it ended, or is held. | `src/t3/mapping.ts:252-254` |
| [`isRunHeld`](#interface-isRunHeld) | function | ×2 | ×2 | A queued run the fork keeps from starting until someone resumes or cancels the queue. | `src/t3/mapping.ts:108-110` |
| [`mergeRunUpdate`](#interface-mergeRunUpdate) | function | ×2 | ×3 | `next` as a run event reports it, keeping the output `previous` already had. | `src/t3/mapping.ts:176-179` |
| [`withoutContextReferences`](#interface-withoutContextReferences) | function | ×2 | ×3 | The text as it was sent, without the references `withContextReferences` appended. | `src/t3/mapping.ts:347-349` |
| [`harnessSessionIdOf`](#interface-harnessSessionIdOf) | function | ×1 | ×2 | The harness's own id of the thread's session, `undefined` before the harness has started it. | `src/t3/mapping.ts:120-124` |
| [`isAssistantTextNeeded`](#interface-isAssistantTextNeeded) | function | ×1 | ×2 | Whether the run's result depends on `hasAssistantText` and the run does not carry it yet. | `src/t3/mapping.ts:182-185` |
| [`isReasoningOptionId`](#interface-isReasoningOptionId) | function | ×1 | ×1 |  | `src/t3/mapping.ts:161-163` |
| [`isUsageNeeded`](#interface-isUsageNeeded) | function | ×1 | ×2 | Whether the run completed and does not carry its usage yet. | `src/t3/mapping.ts:188-190` |
| [`liveRunUsage`](#interface-liveRunUsage) | function | ×1 | ×1 | The usage of active run `runId` so far: the latest live counts of each of its provider turns, summed. A provider turn's… | `src/t3/mapping.ts:213-215` |
| [`nativeSessionIdOf`](#interface-nativeSessionIdOf) | function | ×1 | ×1 | Pi's driver names a session by its file, `&lt;time>_&lt;session id>.jsonl`; every other driver by its id. | `src/t3/mapping.ts:127-131` |
| [`reasoningOptionOf`](#interface-reasoningOptionOf) | function | ×1 | ×1 | The model's reasoning control as the fork's own UI finds it (`isReasoningSelect`): a select the agent marked… | `src/t3/mapping.ts:169-173` |
| [`runTurnUsage`](#interface-runTurnUsage) | function | ×1 | ×1 | The usage of run `runId` summed over its provider turns; `null` without complete counts for each of them. | `src/t3/mapping.ts:202-207` |
| [`thinkingLevelOf`](#interface-thinkingLevelOf) | function | ×1 | ×1 | The selection's reasoning option when it holds one of the contract's levels, else `null`. | `src/t3/mapping.ts:156-159` |
| [`toHarness`](#interface-toHarness) | function | ×1 | ×1 | A provider instance as a harness; the fork's model list carries no context window. | `src/t3/mapping.ts:291-298` |
| [`toModel`](#interface-toModel) | function | ×1 | ×1 |  | `src/t3/mapping.ts:300-302` |
| [`toSessionSummary`](#interface-toSessionSummary) | function | ×1 | ×2 |  | `src/t3/mapping.ts:133-153` |
| [`withContextReferences`](#interface-withContextReferences) | function | ×1 | ×1 | The message text referencing one record per block, and those records; rejects what the fork would drop. | `src/t3/mapping.ts:331-344` |
| [`RunReference`](#interface-RunReference) | type | ×0 | ×0 |  | `src/t3/mapping.ts:87` |
| [`SummarySource`](#interface-SummarySource) | type | ×0 | ×0 | What a summary is made of; the harness's id is absent when unknown. | `src/t3/mapping.ts:113` |

<a id="interface-encodeTurnId"></a>

**`encodeTurnId`** · `src/t3/mapping.ts:89-91` · function · ×7 files · ×11 uses

```ts
export function encodeTurnId(run: RunReference): TurnId
```

<a id="interface-projectionSummary"></a>

**`projectionSummary`** · `src/t3/mapping.ts:115-117` · function · ×5 files · ×6 uses

```ts
export function projectionSummary({ thread, runs, providerThreads }: T3ThreadProjection): SessionSummary
```

<a id="interface-isRunActive"></a>

**`isRunActive`** · `src/t3/mapping.ts:103-105` · function · ×3 files · ×8 uses

```ts
export function isRunActive(run: T3Run): boolean
```

A run that holds the session: running, or queued to run by itself.

<a id="interface-turnResultOf"></a>

**`turnResultOf`** · `src/t3/mapping.ts:260-275` · function · ×3 files · ×3 uses

```ts
export function turnResultOf(run: T3RunWithFacts): TurnResult | undefined
```

The result of a run that has ended, or `undefined` while it is still active.
Throws for a run that `isAssistantTextNeeded` or `isUsageNeeded` and does not carry that fact.

<a id="interface-T3RunWithFacts"></a>

**`T3RunWithFacts`** · `src/t3/mapping.ts:84` · type · ×2 files · ×8 uses

```ts
export type T3RunWithFacts
```

A run with the facts its result depends on, each set where `isAssistantTextNeeded` / `isUsageNeeded` asked.

<a id="interface-decodeTurnId"></a>

**`decodeTurnId`** · `src/t3/mapping.ts:94-100` · function · ×2 files · ×2 uses

```ts
export function decodeTurnId(turn: TurnId): RunReference
```

Rejects `not_found` for a string no `encodeTurnId` made.

<a id="interface-isRunEnded"></a>

**`isRunEnded`** · `src/t3/mapping.ts:252-254` · function · ×2 files · ×3 uses

```ts
export function isRunEnded(run: T3Run): boolean
```

Whether the run has a result (`turnResultOf` answers one): it ended, or is held.

<a id="interface-isRunHeld"></a>

**`isRunHeld`** · `src/t3/mapping.ts:108-110` · function · ×2 files · ×2 uses

```ts
export function isRunHeld(run: T3Run): boolean
```

A queued run the fork keeps from starting until someone resumes or cancels the queue.

<a id="interface-mergeRunUpdate"></a>

**`mergeRunUpdate`** · `src/t3/mapping.ts:176-179` · function · ×2 files · ×3 uses

```ts
export function mergeRunUpdate(previous: T3Run | undefined, next: T3RunWithFacts): T3RunWithFacts
```

`next` as a run event reports it, keeping the output `previous` already had.

<a id="interface-withoutContextReferences"></a>

**`withoutContextReferences`** · `src/t3/mapping.ts:347-349` · function · ×2 files · ×3 uses

```ts
export function withoutContextReferences(text: string): string
```

The text as it was sent, without the references `withContextReferences` appended.

<a id="interface-harnessSessionIdOf"></a>

**`harnessSessionIdOf`** · `src/t3/mapping.ts:120-124` · function · ×1 files · ×2 uses

```ts
export function harnessSessionIdOf(thread: T3Thread, providerThreads: T3ProviderThread[]): string | undefined
```

The harness's own id of the thread's session, `undefined` before the harness has started it.

<a id="interface-isAssistantTextNeeded"></a>

**`isAssistantTextNeeded`** · `src/t3/mapping.ts:182-185` · function · ×1 files · ×2 uses

```ts
export function isAssistantTextNeeded(run: T3RunWithFacts): boolean
```

Whether the run's result depends on `hasAssistantText` and the run does not carry it yet.

<a id="interface-isReasoningOptionId"></a>

**`isReasoningOptionId`** · `src/t3/mapping.ts:161-163` · function · ×1 files · ×1 uses

```ts
export function isReasoningOptionId(id: string): boolean
```

<a id="interface-isUsageNeeded"></a>

**`isUsageNeeded`** · `src/t3/mapping.ts:188-190` · function · ×1 files · ×2 uses

```ts
export function isUsageNeeded(run: T3RunWithFacts): boolean
```

Whether the run completed and does not carry its usage yet.

<a id="interface-liveRunUsage"></a>

**`liveRunUsage`** · `src/t3/mapping.ts:213-215` · function · ×1 files · ×1 uses

```ts
export function liveRunUsage(records: RunUsageRecords, runId: string): TurnUsage
```

The usage of active run `runId` so far: the latest live counts of each of its provider turns, summed. A provider
turn's live counts are those of its latest model message; cache writes are not reported live and stay in the input.

<a id="interface-nativeSessionIdOf"></a>

**`nativeSessionIdOf`** · `src/t3/mapping.ts:127-131` · function · ×1 files · ×1 uses

```ts
export function nativeSessionIdOf({ nativeThreadRef }: T3ProviderThread): string | undefined
```

Pi's driver names a session by its file, `<time>_<session id>.jsonl`; every other driver by its id.

<a id="interface-reasoningOptionOf"></a>

**`reasoningOptionOf`** · `src/t3/mapping.ts:169-173` · function · ×1 files · ×1 uses

```ts
export function reasoningOptionOf(model: T3ProviderModel): T3ModelOptionDescriptor | undefined
```

The model's reasoning control as the fork's own UI finds it (`isReasoningSelect`): a select the agent marked
`reasoning`, or one with a known reasoning id.

<a id="interface-runTurnUsage"></a>

**`runTurnUsage`** · `src/t3/mapping.ts:202-207` · function · ×1 files · ×1 uses

```ts
export function runTurnUsage(records: RunUsageRecords, runId: string): TurnUsage | null
```

The usage of run `runId` summed over its provider turns; `null` without complete counts for each of them.

<a id="interface-thinkingLevelOf"></a>

**`thinkingLevelOf`** · `src/t3/mapping.ts:156-159` · function · ×1 files · ×1 uses

```ts
export function thinkingLevelOf(selection: T3ModelSelection): ThinkingLevel | null
```

The selection's reasoning option when it holds one of the contract's levels, else `null`.

<a id="interface-toHarness"></a>

**`toHarness`** · `src/t3/mapping.ts:291-298` · function · ×1 files · ×1 uses

```ts
export function toHarness(provider: T3Provider, capabilities: ReadonlySet<Capability>): Harness
```

A provider instance as a harness; the fork's model list carries no context window.

<a id="interface-toModel"></a>

**`toModel`** · `src/t3/mapping.ts:300-302` · function · ×1 files · ×1 uses

```ts
export function toModel(model: T3ProviderModel): Model
```

<a id="interface-toSessionSummary"></a>

**`toSessionSummary`** · `src/t3/mapping.ts:133-153` · function · ×1 files · ×2 uses

```ts
export function toSessionSummary({ thread, runs, harnessSessionId }: SummarySource): SessionSummary
```

<a id="interface-withContextReferences"></a>

**`withContextReferences`** · `src/t3/mapping.ts:331-344` · function · ×1 files · ×1 uses

```ts
export function withContextReferences(
  text: string,
  blocks: readonly ContextBlock[],
): { text: string; context: T3MessageContext }
```

The message text referencing one record per block, and those records; rejects what the fork would drop.

<a id="interface-RunReference"></a>

**`RunReference`** · `src/t3/mapping.ts:87` · type · ×0 files · ×0 uses

```ts
export type RunReference
```

<a id="interface-SummarySource"></a>

**`SummarySource`** · `src/t3/mapping.ts:113` · type · ×0 files · ×0 uses

```ts
export type SummarySource
```

What a summary is made of; the harness's id is absent when unknown.
