# `packages/agent-factory/src/wave/wave-proof-gate.ts`

Holds back a wave's tasks until the checks passed on the commit they start from, and re-runs failed checks

A gate proof is a run of the repository's checks on the target branch's tip before a wave of tasks builds on it. Without this gate, tasks would start on a broken base and be blamed for its failures. The wave runner asks it before starting tasks, and a retry uses it to prove a newer tip.

Consumes:
- The proof runs and their results
- The plan store's cross-repository dependencies, for a plan's wave
- The wave records, for the commits their merges produced

Provides:
- Whether tasks may start: passed, still running, or failed with a detail that says what to do
- A new proof event after moving the wave's central branch to the target's current tip
- Whether a wave's merge produced a commit, handed to the shared proof code that may not read wave records

Invariants:
- A wave without a proof counts as passed; so does one whose proof was flaky
- Proving again works only while the wave's central branch is still empty

Facts:
- Proving again reads the plan store's dependencies of now, not those stored on the wave's declaration
- The new event carries no proof when the tip has no merge gates or a wave's merge produced it; a tip with a passed proof carries that proof
- Only waves written to within 24 hours or still open are looked at for a merge commit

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
