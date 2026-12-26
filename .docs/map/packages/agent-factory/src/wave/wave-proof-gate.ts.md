# `packages/agent-factory/src/wave/wave-proof-gate.ts`

Holds back a wave's tasks until the checks passed on the commit they start from, and re-runs failed checks

A gate proof is a run of the repository's checks on the target branch's tip before a wave of tasks builds on it. Without this gate, tasks would start on a broken base and be blamed for its failures. The wave runner asks it before starting tasks, and a retry uses it to prove a newer tip.

Consumes:
- The proof runs and their results
- The plan store's cross-repository dependencies, for a plan's wave
- The merges of a repository's waves, for the commits they produced
- The plan's lookup of the commits its landings produced, given by the caller of a new proof on retry: plan/ lies above wave/

Provides:
- Whether tasks may start: passed, still running, or failed with a detail that says what to do
- A new proof event after moving the wave's central branch to the target's current tip
- Whether a wave's merge produced a commit, handed to the shared proof code that may not read wave records
- The proof of the base a wave leaves the queue on, without one when the commit is known green

Invariants:
- A wave without a proof counts as passed; so does one whose proof was flaky
- Proving again works only while the wave's central branch is still empty

Facts:
- A wave that cannot be read counts as not having merged the commit: a wrong no only costs a proof, a wrong yes would skip one
- Proving again reads the plan store's dependencies of now, not those stored on the wave's declaration
- The new event carries no proof when the tip has no merge gates or a wave's merge or a plan's landing produced it; a tip with a passed proof carries that proof

## Directory

- [`packages/agent-factory/src/wave/`](../wave.md)

## Imports

- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/central-worktree/central.ts`](../central-worktree/central.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/wave/wave-queue.ts`](wave-queue.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](wave-store.ts.md)

## Imported by

- [`packages/agent-factory/src/plan/sync-facts.ts`](../plan/sync-facts.ts.md)
- [`packages/agent-factory/src/views/brainstorm-answer.ts`](../views/brainstorm-answer.ts.md)
- [`packages/agent-factory/src/wave/wave-build.ts`](wave-build.ts.md)
- [`packages/agent-factory/src/wave/wave-declare.ts`](wave-declare.ts.md)
- [`packages/agent-factory/src/wave/wave-queue.ts`](wave-queue.ts.md)
- [`packages/agent-factory/src/wave/wave-retry.ts`](wave-retry.ts.md)
- [`packages/agent-factory/src/wave/wave-review.ts`](wave-review.ts.md)
- [`packages/agent-factory/src/wave/wave-task-start.ts`](wave-task-start.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`isWaveMerge`](#interface-isWaveMerge) | function | ×3 | ×3 | Whether a wave's merge, however old, produced `commit`: its gates ran on that tree, so the commit is green without a… | `packages/agent-factory/src/wave/wave-proof-gate.ts:22-24` |
| [`proofGate`](#interface-proofGate) | function | ×3 | ×3 | Whether the wave's tasks may start: its gate proof (none, passed or flaky) passed, still runs, or failed. | `packages/agent-factory/src/wave/wave-proof-gate.ts:27-36` |
| [`proveBase`](#interface-proveBase) | function | ×1 | ×1 | Proves the target's commit `base` the wave's branch was just cut from; answers the `proof` event, without a proof when… | `packages/agent-factory/src/wave/wave-proof-gate.ts:54-58` |
| [`reproveWave`](#interface-reproveWave) | function | ×1 | ×1 | `waves.retry` on a wave whose gate proof failed or was interrupted: its still empty branch moves to the target's tip,… | `packages/agent-factory/src/wave/wave-proof-gate.ts:42-51` |
| [`ProofGate`](#interface-ProofGate) | type | ×0 | ×0 |  | `packages/agent-factory/src/wave/wave-proof-gate.ts:19` |

<a id="interface-isWaveMerge"></a>

**`isWaveMerge`** · `packages/agent-factory/src/wave/wave-proof-gate.ts:22-24` · function · ×3 files · ×3 uses

```ts
export async function isWaveMerge(repo: string, commit: string): Promise<boolean>
```

Whether a wave's merge, however old, produced `commit`: its gates ran on that tree, so the commit is green without a proof.

<a id="interface-proofGate"></a>

**`proofGate`** · `packages/agent-factory/src/wave/wave-proof-gate.ts:27-36` · function · ×3 files · ×3 uses

```ts
export async function proofGate(fold: Pick<WaveFold, "proof" | "target">): Promise<ProofGate>
```

Whether the wave's tasks may start: its gate proof (none, passed or flaky) passed, still runs, or failed.

<a id="interface-proveBase"></a>

**`proveBase`** · `packages/agent-factory/src/wave/wave-proof-gate.ts:54-58` · function · ×1 files · ×1 uses

```ts
export async function proveBase(fold: WaveFold, base: string, env: RunnerEnv, isPlanLanding: LandedCommits["isPlanLanding"]): Promise<ProofEvent>
```

Proves the target's commit `base` the wave's branch was just cut from; answers the `proof` event, without a proof when the commit is known green.

<a id="interface-reproveWave"></a>

**`reproveWave`** · `packages/agent-factory/src/wave/wave-proof-gate.ts:42-51` · function · ×1 files · ×1 uses

```ts
export async function reproveWave(fold: WaveFold, env: RunnerEnv, isPlanLanding: LandedCommits["isPlanLanding"]): Promise<ProofEvent | null>
```

`waves.retry` on a wave whose gate proof failed or was interrupted: its still empty branch moves to the target's
tip, which is proven again (`proveCentral`). Resolves with the `proof` event for that tip; null when its proof is fine.

<a id="interface-ProofGate"></a>

**`ProofGate`** · `packages/agent-factory/src/wave/wave-proof-gate.ts:19` · type · ×0 files · ×0 uses

```ts
export type ProofGate
```
