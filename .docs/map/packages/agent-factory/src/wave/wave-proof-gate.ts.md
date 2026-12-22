# `packages/agent-factory/src/wave/wave-proof-gate.ts`

The proof gate of a wave: its tasks start only once the gate proof of its base passed (`proofGate`), and `waves.retry`…

## Directory

- [`packages/agent-factory/src/wave/`](../wave.md)

## Imports

- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/wave/gates-prove.ts`](gates-prove.ts.md)
- [`packages/agent-factory/src/wave/wave-queue.ts`](wave-queue.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](wave-store.ts.md)

## Imported by

- [`packages/agent-factory/src/wave/wave-build.ts`](wave-build.ts.md)
- [`packages/agent-factory/src/wave/wave-retry.ts`](wave-retry.ts.md)
- [`packages/agent-factory/src/wave/wave-task-start.ts`](wave-task-start.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`proofGate`](#interface-proofGate) | function | ×2 | ×2 | Whether the wave's tasks may start: its gate proof (none, passed or flaky) passed, still runs, or failed. | `packages/agent-factory/src/wave/wave-proof-gate.ts:17-26` |
| [`reproveWave`](#interface-reproveWave) | function | ×1 | ×1 | `waves.retry` on a wave whose gate proof failed or was interrupted: its still empty branch moves to the target's tip,… | `packages/agent-factory/src/wave/wave-proof-gate.ts:32-44` |
| [`ProofGate`](#interface-ProofGate) | type | ×0 | ×0 |  | `packages/agent-factory/src/wave/wave-proof-gate.ts:14` |

<a id="interface-proofGate"></a>

**`proofGate`** · `packages/agent-factory/src/wave/wave-proof-gate.ts:17-26` · function · ×2 files · ×2 uses

```ts
export async function proofGate(fold: Pick<WaveFold, "proof" | "target">): Promise<ProofGate>
```

Whether the wave's tasks may start: its gate proof (none, passed or flaky) passed, still runs, or failed.

<a id="interface-reproveWave"></a>

**`reproveWave`** · `packages/agent-factory/src/wave/wave-proof-gate.ts:32-44` · function · ×1 files · ×1 uses

```ts
export async function reproveWave(fold: WaveFold, env: RunnerEnv): Promise<NewWaveEvent | null>
```

`waves.retry` on a wave whose gate proof failed or was interrupted: its still empty branch moves to the target's
tip, which is proven again (`baseProof`). Resolves with the `proof` event for that tip; null when its proof is fine.

<a id="interface-ProofGate"></a>

**`ProofGate`** · `packages/agent-factory/src/wave/wave-proof-gate.ts:14` · type · ×0 files · ×0 uses

```ts
export type ProofGate
```
