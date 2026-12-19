# `src/t3/threadRuns.ts`

Follows one thread's runs over the fork's `orchestration.subscribeThread` stream until a condition holds. One…

## Directory

- [`src/t3/`](../t3.md)

## Imports

- [`src/t3/errors.ts`](errors.ts.md)
- [`src/t3/wire.ts`](wire.ts.md)
- [`src/t3/wireTypes.ts`](wireTypes.ts.md)

## Imported by

- [`src/t3/checkpoints.ts`](checkpoints.ts.md)
- [`src/t3/engine.ts`](engine.ts.md)
- [`src/t3/turnControl.ts`](turnControl.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`watchThreadRuns`](#interface-watchThreadRuns) | function | ×3 | ×4 | Resolves with the first value `answer` returns for the thread's runs as they change. `answer` sees the runs after the… | `src/t3/threadRuns.ts:21-27` |
| [`subscribeThread`](#interface-subscribeThread) | function | ×2 | ×2 | The thread's `orchestration.subscribeThread` stream: a snapshot first, then events, text deltas and more. Fails with… | `src/t3/threadRuns.ts:48-50` |
| [`ThreadRuns`](#interface-ThreadRuns) | type | ×0 | ×0 | Runs of one thread by run id, as they stand. | `src/t3/threadRuns.ts:15` |
| [`applyToRuns`](#interface-applyToRuns) | function | ×0 | ×0 | Applies a stream value to `runs` (a snapshot replaces them all); answers whether it changed them. | `src/t3/threadRuns.ts:53-65` |

<a id="interface-watchThreadRuns"></a>

**`watchThreadRuns`** · `src/t3/threadRuns.ts:21-27` · function · ×3 files · ×4 uses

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

**`subscribeThread`** · `src/t3/threadRuns.ts:48-50` · function · ×2 files · ×2 uses

```ts
export function subscribeThread(wire: Wire, threadId: string): AsyncIterable<T3ThreadStreamItem>
```

The thread's `orchestration.subscribeThread` stream: a snapshot first, then events, text deltas and more.
Fails with `WireError`; ending the iteration ends the subscription on the server.

<a id="interface-ThreadRuns"></a>

**`ThreadRuns`** · `src/t3/threadRuns.ts:15` · type · ×0 files · ×0 uses

```ts
export type ThreadRuns
```

Runs of one thread by run id, as they stand.

<a id="interface-applyToRuns"></a>

**`applyToRuns`** · `src/t3/threadRuns.ts:53-65` · function · ×0 files · ×0 uses

```ts
export function applyToRuns(runs: Map<string, T3Run>, item: T3ThreadStreamItem): boolean
```

Applies a stream value to `runs` (a snapshot replaces them all); answers whether it changed them.
