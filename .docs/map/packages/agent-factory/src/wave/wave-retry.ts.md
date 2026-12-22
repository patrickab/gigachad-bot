# `packages/agent-factory/src/wave/wave-retry.ts`

`waves.retry`: a blocked or interrupted wave run again (`retryWave`), with its interrupted tasks.

## Directory

- [`packages/agent-factory/src/wave/`](../wave.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](../task/tasks.ts.md)
- [`packages/agent-factory/src/wave/gates-prove.ts`](gates-prove.ts.md)
- [`packages/agent-factory/src/wave/wave-proof-gate.ts`](wave-proof-gate.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](wave-store.ts.md)
- [`packages/agent-factory/src/wave/wave-task-steps.ts`](wave-task-steps.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](wave-views.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-waves.ts`](../actions/actions-waves.ts.md)
- [`packages/agent-factory/src/wave/wave-runner.ts`](wave-runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`retryOnGreenTarget`](#interface-retryOnGreenTarget) | function | ×1 | ×1 | Retries a wave blocked by gates through `retryWave` when the tip of one of `branches` (the branches it descends from)… | `packages/agent-factory/src/wave/wave-retry.ts:100-110` |
| [`retryWave`](#interface-retryWave) | function | ×1 | ×1 |  | `packages/agent-factory/src/wave/wave-retry.ts:41-86` |
| [`RetryBase`](#interface-RetryBase) | type | ×0 | ×0 | The tip of the wave's target a retry works from; `conflict` when syncing a plan's central branch conflicts. | `packages/agent-factory/src/wave/wave-retry.ts:24` |
| [`isRetryDue`](#interface-isRetryDue) | function | ×0 | ×0 | Whether a wave blocked by gates gets its one automatic retry on a tip: the tip's first passing proof ended after the… | `packages/agent-factory/src/wave/wave-retry.ts:89-94` |

<a id="interface-retryOnGreenTarget"></a>

**`retryOnGreenTarget`** · `packages/agent-factory/src/wave/wave-retry.ts:100-110` · function · ×1 files · ×1 uses

```ts
export async function retryOnGreenTarget(fold: WaveFold, branches: readonly string[], env: RunnerEnv, retryBase: RetryBase): Promise<boolean>
```

Retries a wave blocked by gates through `retryWave` when the tip of one of `branches` (the branches it descends from)
is due (`isRetryDue`); a retry that did not end blocked again notes it to the supervisor. Resolves whether it retried.

<a id="interface-retryWave"></a>

**`retryWave`** · `packages/agent-factory/src/wave/wave-retry.ts:41-86` · function · ×1 files · ×1 uses

```ts
export async function retryWave(waveId: string, env: RunnerEnv | undefined, retryBase: RetryBase): Promise<RetryResult>
```

<a id="interface-RetryBase"></a>

**`RetryBase`** · `packages/agent-factory/src/wave/wave-retry.ts:24` · type · ×0 files · ×0 uses

```ts
export type RetryBase
```

The tip of the wave's target a retry works from; `conflict` when syncing a plan's central branch conflicts.

<a id="interface-isRetryDue"></a>

**`isRetryDue`** · `packages/agent-factory/src/wave/wave-retry.ts:89-94` · function · ×0 files · ×0 uses

```ts
export function isRetryDue(fold: Pick<WaveFold, "stage" | "reason" | "spent">, tipProofs: readonly Pick<ProofView, "state" | "endedAt">[]): boolean
```

Whether a wave blocked by gates gets its one automatic retry on a tip: the tip's first passing proof ended after the block.
