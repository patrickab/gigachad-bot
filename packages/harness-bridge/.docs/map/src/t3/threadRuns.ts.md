# `src/t3/threadRuns.ts`

Follows one thread's runs over the fork's `orchestration.subscribeThread` stream until a condition holds. One…

## Directory

- [`src/t3/`](../t3.md)

## Imports

- [`src/t3/contextUsage.ts`](contextUsage.ts.md)
- [`src/t3/errors.ts`](errors.ts.md)
- [`src/t3/mapping.ts`](mapping.ts.md)
- [`src/t3/transcriptItems.ts`](transcriptItems.ts.md)
- [`src/t3/wire.ts`](wire.ts.md)
- [`src/t3/wireTypes.ts`](wireTypes.ts.md)

## Imported by

- [`src/t3/checkpoints.ts`](checkpoints.ts.md)
- [`src/t3/engine.ts`](engine.ts.md)
- [`src/t3/events.ts`](events.ts.md)
- [`src/t3/injectedContext.ts`](injectedContext.ts.md)
- [`src/t3/runHooks.ts`](runHooks.ts.md)
- [`src/t3/turnControl.ts`](turnControl.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`watchThreadRuns`](#interface-watchThreadRuns) | function | ×4 | ×5 | Resolves with the first value `answer` returns for the thread's runs as they change. `answer` sees the runs after the… | `src/t3/threadRuns.ts:30-36` |
| [`subscribeThread`](#interface-subscribeThread) | function | ×3 | ×3 | The thread's `orchestration.subscribeThread` stream: a snapshot first, then events, text deltas and more. Fails with… | `src/t3/threadRuns.ts:58-60` |
| [`withRunResultFacts`](#interface-withRunResultFacts) | function | ×2 | ×2 | `run` with `hasAssistantText` and `usage` read from the fork where its result needs them. | `src/t3/threadRuns.ts:86-89` |
| [`applyToRuns`](#interface-applyToRuns) | function | ×1 | ×2 | Applies a stream value to `runs` (a snapshot replaces them all); answers whether it changed them. | `src/t3/threadRuns.ts:63-83` |
| [`isAssistantTextItemOf`](#interface-isAssistantTextItemOf) | function | ×1 | ×1 | An assistant item with text; the fork reads no output from blank text either (its bareRunOutput.ts). | `src/t3/threadRuns.ts:118-120` |
| [`ThreadRuns`](#interface-ThreadRuns) | type | ×0 | ×0 | Runs of one thread by run id, as they stand. | `src/t3/threadRuns.ts:24` |

<a id="interface-watchThreadRuns"></a>

**`watchThreadRuns`** · `src/t3/threadRuns.ts:30-36` · function · ×4 files · ×5 uses

```ts
export function watchThreadRuns<Answer>(
  wire: Wire,
  threadId: string,
  answer: (runs: ThreadRuns) => Answer | undefined,
): Promise<Answer>
```

Resolves with the first value `answer` returns for the thread's runs as they change.
`answer` sees the runs after the snapshot and after every run event; `undefined` keeps waiting.

<a id="interface-subscribeThread"></a>

**`subscribeThread`** · `src/t3/threadRuns.ts:58-60` · function · ×3 files · ×3 uses

```ts
export function subscribeThread(wire: Wire, threadId: string): AsyncIterable<T3ThreadStreamItem>
```

The thread's `orchestration.subscribeThread` stream: a snapshot first, then events, text deltas and more.
Fails with `WireError`; ending the iteration ends the subscription on the server.

<a id="interface-withRunResultFacts"></a>

**`withRunResultFacts`** · `src/t3/threadRuns.ts:86-89` · function · ×2 files · ×2 uses

```ts
export async function withRunResultFacts(wire: Wire, run: T3RunWithFacts): Promise<T3RunWithFacts>
```

`run` with `hasAssistantText` and `usage` read from the fork where its result needs them.

<a id="interface-applyToRuns"></a>

**`applyToRuns`** · `src/t3/threadRuns.ts:63-83` · function · ×1 files · ×2 uses

```ts
export function applyToRuns(runs: Map<string, T3RunWithFacts>, item: T3ThreadStreamItem): boolean
```

Applies a stream value to `runs` (a snapshot replaces them all); answers whether it changed them.

<a id="interface-isAssistantTextItemOf"></a>

**`isAssistantTextItemOf`** · `src/t3/threadRuns.ts:118-120` · function · ×1 files · ×1 uses

```ts
export function isAssistantTextItemOf(runId: string, item: RunFactRecords["turnItems"][number]): boolean
```

An assistant item with text; the fork reads no output from blank text either (its bareRunOutput.ts).

<a id="interface-ThreadRuns"></a>

**`ThreadRuns`** · `src/t3/threadRuns.ts:24` · type · ×0 files · ×0 uses

```ts
export type ThreadRuns
```

Runs of one thread by run id, as they stand.
