# `packages/agent-factory/src/central-worktree/proof.ts`

Runs a branch's blocking checks on its tip in the background and records whether work may build on it.

A proof runs the merge checks of factory.yaml on one commit of a central or target branch in a throwaway worktree. It exists so that nothing builds on or merges a tip that fails them.

Consumes:
- The blocking checks of factory.yaml at the proven commit
- The detached job lifecycle and pid locks
- Knowledge of which commits the factory landed itself, handed in by the caller

Provides:
- A stored record per proof with its steps and end, running or interrupted while it has none
- The answer whether a target's commit may be merged into the branches below it

Facts:
- The caller's abort signal stops a run: it cancels the checks and leaves no end; the process signals are the runner's (wave/gates-prove-runner.ts)
- Each failing step is rerun once; passing then, the proof is flaky
- The worktree is removed before the end is written

## Directory

- [`packages/agent-factory/src/central-worktree/`](../central-worktree.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/config.ts`](../base/config.ts.md)
- [`packages/agent-factory/src/base/dependency-checkouts.ts`](../base/dependency-checkouts.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/home.ts`](../base/home.ts.md)
- [`packages/agent-factory/src/base/job.ts`](../base/job.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](../base/lock.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/spawn.ts`](../base/spawn.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/pool/pi-slots-folder.ts`](../pool/pi-slots-folder.ts.md)
- [`packages/agent-factory/src/task/gates.ts`](../task/gates.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/task/state.ts`](../task/state.ts.md)

## Imported by

- [`packages/agent-factory/src/central-worktree/central.ts`](central.ts.md)
- [`packages/agent-factory/src/central-worktree/sync.ts`](sync.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LandedCommits`](#interface-LandedCommits) | interface | ×7 | ×9 | Which commits the factory's own landings produced, read from records of higher areas. | `packages/agent-factory/src/central-worktree/proof.ts:76-81` |
| [`ProofView`](#interface-ProofView) | interface | ×7 | ×9 |  | `packages/agent-factory/src/central-worktree/proof.ts:63-73` |
| [`proofView`](#interface-proofView) | function | ×7 | ×7 |  | `packages/agent-factory/src/central-worktree/proof.ts:140-142` |
| [`proveCentral`](#interface-proveCentral) | function | ×5 | ×4 | The id of the proof of `branch`'s tip `commit`; null when it is green without one (`needsProof`). | `packages/agent-factory/src/central-worktree/proof.ts:231-236` |
| [`proofRests`](#interface-proofRests) | function | ×4 | ×3 | It ends no more by itself: ended, or interrupted. | `packages/agent-factory/src/central-worktree/proof.ts:177-179` |
| [`proofKind`](#interface-proofKind) | constant | ×3 | ×2 | A proof as a detached job. | `packages/agent-factory/src/central-worktree/proof.ts:130-138` |
| [`proofNeedsAttention`](#interface-proofNeedsAttention) | function | ×3 | ×3 | It waits for the supervisor: `failing` or interrupted. | `packages/agent-factory/src/central-worktree/proof.ts:182-184` |
| [`recordedTargetGate`](#interface-recordedTargetGate) | function | ×3 | ×2 | `targetGate` from what is recorded, starting nothing; null when only a new proof can tell. | `packages/agent-factory/src/central-worktree/proof.ts:296-304` |
| [`targetGate`](#interface-targetGate) | function | ×3 | ×2 | Whether `commit` of `target` may be merged into the branches below it. One that no landing produced is proven… | `packages/agent-factory/src/central-worktree/proof.ts:288-293` |
| [`EndedProof`](#interface-EndedProof) | type | ×2 | ×1 | What `runProof` answers of the proof it ended. | `packages/agent-factory/src/central-worktree/proof.ts:125` |
| [`failingProof`](#interface-failingProof) | function | ×2 | ×1 | The latest failing proof of `commit` in `repo`, if one ended. | `packages/agent-factory/src/central-worktree/proof.ts:266-268` |
| [`findProof`](#interface-findProof) | function | ×2 | ×1 | The proof whose id is `id` or starts with it. | `packages/agent-factory/src/central-worktree/proof.ts:172-174` |
| [`proofsDir`](#interface-proofsDir) | function | ×2 | ×1 |  | `packages/agent-factory/src/central-worktree/proof.ts:93-95` |
| [`proofsOf`](#interface-proofsOf) | function | ×2 | ×1 | The views of the proofs Pi session `origin` declared. | `packages/agent-factory/src/central-worktree/proof.ts:187-189` |
| [`proofsOfCommit`](#interface-proofsOfCommit) | function | ×2 | ×1 |  | `packages/agent-factory/src/central-worktree/proof.ts:255-258` |
| [`proveBranch`](#interface-proveBranch) | function | ×2 | ×1 | `gates.prove`: a new proof of `branch`'s tip in `repo` started, whatever proofs of it exist; answers its view. | `packages/agent-factory/src/central-worktree/proof.ts:220-224` |
| [`redProof`](#interface-redProof) | function | ×2 | ×1 | The latest failing proof of `commit` in `repo` while no proof of it passed or runs (`proveCentral` would start one). | `packages/agent-factory/src/central-worktree/proof.ts:271-275` |
| [`runProof`](#interface-runProof) | function | ×2 | ×1 | Runs proof `id`: worktree, `after_create`, `merge_gates`, then removes the worktree and records the end, which it… | `packages/agent-factory/src/central-worktree/proof.ts:323-371` |
| [`ProofState`](#interface-ProofState) | type | ×1 | ×0 |  | `packages/agent-factory/src/central-worktree/proof.ts:39` |
| [`failingLogPath`](#interface-failingLogPath) | constant | ×1 | ×0 |  | `packages/agent-factory/src/central-worktree/proof.ts:98` |
| [`FailureCause`](#interface-FailureCause) | type | ×0 | ×0 | `environment`: the worktree, a hook, or a gate that ended with `INFRA_EXIT`; the proof says nothing about the commit. | `packages/agent-factory/src/central-worktree/proof.ts:53` |
| [`ProofDeclaration`](#interface-ProofDeclaration) | interface | ×0 | ×0 |  | `packages/agent-factory/src/central-worktree/proof.ts:41-50` |
| [`ProofOptions`](#interface-ProofOptions) | interface | ×0 | ×0 | A lookup of `LandedCommits` left out: such a commit is proven like any other. | `packages/agent-factory/src/central-worktree/proof.ts:84-89` |
| [`ProofStep`](#interface-ProofStep) | interface | ×0 | ×0 |  | `packages/agent-factory/src/central-worktree/proof.ts:55-61` |
| [`TargetGate`](#interface-TargetGate) | type | ×0 | ×0 |  | `packages/agent-factory/src/central-worktree/proof.ts:279` |

<a id="interface-LandedCommits"></a>

**`LandedCommits`** · `packages/agent-factory/src/central-worktree/proof.ts:76-81` · interface · ×7 files · ×9 uses

```ts
export interface LandedCommits
```

Which commits the factory's own landings produced, read from records of higher areas.

<a id="interface-ProofView"></a>

**`ProofView`** · `packages/agent-factory/src/central-worktree/proof.ts:63-73` · interface · ×7 files · ×9 uses

```ts
export interface ProofView extends ProofDeclaration
```

<a id="interface-proofView"></a>

**`proofView`** · `packages/agent-factory/src/central-worktree/proof.ts:140-142` · function · ×7 files · ×7 uses

```ts
export async function proofView(id: string): Promise<ProofView>
```

<a id="interface-proveCentral"></a>

**`proveCentral`** · `packages/agent-factory/src/central-worktree/proof.ts:231-236` · function · ×5 files · ×4 uses

```ts
export async function proveCentral(repo: string, branch: string, commit: string, origin: string | null, env: RunnerEnv, options: ProofOptions = {}): Promise<string | null>
```

The id of the proof of `branch`'s tip `commit`; null when it is green without one (`needsProof`).
- A passed, flaky or running proof of the commit is reused, else a new one starts, its end told to session `origin`
- One lock per commit, so callers at the same moment share the proof

<a id="interface-proofRests"></a>

**`proofRests`** · `packages/agent-factory/src/central-worktree/proof.ts:177-179` · function · ×4 files · ×3 uses

```ts
export function proofRests(view: ProofView): boolean
```

It ends no more by itself: ended, or interrupted.

<a id="interface-proofKind"></a>

**`proofKind`** · `packages/agent-factory/src/central-worktree/proof.ts:130-138` · constant · ×3 files · ×2 uses

```ts
export const proofKind: JobKind<ProofRecord>
```

A proof as a detached job.

<a id="interface-proofNeedsAttention"></a>

**`proofNeedsAttention`** · `packages/agent-factory/src/central-worktree/proof.ts:182-184` · function · ×3 files · ×3 uses

```ts
export function proofNeedsAttention(view: ProofView): boolean
```

It waits for the supervisor: `failing` or interrupted.

<a id="interface-recordedTargetGate"></a>

**`recordedTargetGate`** · `packages/agent-factory/src/central-worktree/proof.ts:296-304` · function · ×3 files · ×2 uses

```ts
export async function recordedTargetGate(repo: string, commit: string, landed: Partial<LandedCommits> = {}): Promise<TargetGate | null>
```

`targetGate` from what is recorded, starting nothing; null when only a new proof can tell.

<a id="interface-targetGate"></a>

**`targetGate`** · `packages/agent-factory/src/central-worktree/proof.ts:288-293` · function · ×3 files · ×2 uses

```ts
export async function targetGate(repo: string, target: string, commit: string, fallbackOrigin: string | null, env: RunnerEnv, landed: Partial<LandedCommits> = {}): Promise<TargetGate>
```

Whether `commit` of `target` may be merged into the branches below it. One that no landing produced is proven
(`proveCentral`) with `fallbackOrigin` told of its end: every commit the factory authored is green already, so the
author of an unproven commit is outside it.

<a id="interface-EndedProof"></a>

**`EndedProof`** · `packages/agent-factory/src/central-worktree/proof.ts:125` · type · ×2 files · ×1 uses

```ts
export type EndedProof
```

What `runProof` answers of the proof it ended.

<a id="interface-failingProof"></a>

**`failingProof`** · `packages/agent-factory/src/central-worktree/proof.ts:266-268` · function · ×2 files · ×1 uses

```ts
export async function failingProof(repo: string, commit: string): Promise<ProofView | undefined>
```

The latest failing proof of `commit` in `repo`, if one ended.

<a id="interface-findProof"></a>

**`findProof`** · `packages/agent-factory/src/central-worktree/proof.ts:172-174` · function · ×2 files · ×1 uses

```ts
export async function findProof(id: string): Promise<string>
```

The proof whose id is `id` or starts with it.

<a id="interface-proofsDir"></a>

**`proofsDir`** · `packages/agent-factory/src/central-worktree/proof.ts:93-95` · function · ×2 files · ×1 uses

```ts
export function proofsDir(): string
```

<a id="interface-proofsOf"></a>

**`proofsOf`** · `packages/agent-factory/src/central-worktree/proof.ts:187-189` · function · ×2 files · ×1 uses

```ts
export async function proofsOf(origin: string): Promise<ProofView[]>
```

The views of the proofs Pi session `origin` declared.

<a id="interface-proofsOfCommit"></a>

**`proofsOfCommit`** · `packages/agent-factory/src/central-worktree/proof.ts:255-258` · function · ×2 files · ×1 uses

```ts
export async function proofsOfCommit(repo: string, commit: string): Promise<ProofView[]>
```

<a id="interface-proveBranch"></a>

**`proveBranch`** · `packages/agent-factory/src/central-worktree/proof.ts:220-224` · function · ×2 files · ×1 uses

```ts
export async function proveBranch(repo: string, branch: string, origin: string | null, env: RunnerEnv): Promise<ProofView>
```

`gates.prove`: a new proof of `branch`'s tip in `repo` started, whatever proofs of it exist; answers its view.

<a id="interface-redProof"></a>

**`redProof`** · `packages/agent-factory/src/central-worktree/proof.ts:271-275` · function · ×2 files · ×1 uses

```ts
export async function redProof(repo: string, commit: string): Promise<ProofView | undefined>
```

The latest failing proof of `commit` in `repo` while no proof of it passed or runs (`proveCentral` would start one).

<a id="interface-runProof"></a>

**`runProof`** · `packages/agent-factory/src/central-worktree/proof.ts:323-371` · function · ×2 files · ×1 uses

```ts
export async function runProof(id: string, stop: AbortSignal): Promise<EndedProof | null>
```

Runs proof `id`: worktree, `after_create`, `merge_gates`, then removes the worktree and records the end, which it
answers. One stopped by `stop` records no end and answers null: the proof reads as interrupted.

<a id="interface-ProofState"></a>

**`ProofState`** · `packages/agent-factory/src/central-worktree/proof.ts:39` · type · ×1 files · ×0 uses

```ts
export type ProofState
```

<a id="interface-failingLogPath"></a>

**`failingLogPath`** · `packages/agent-factory/src/central-worktree/proof.ts:98` · constant · ×1 files · ×0 uses

```ts
export const failingLogPath
```

<a id="interface-FailureCause"></a>

**`FailureCause`** · `packages/agent-factory/src/central-worktree/proof.ts:53` · type · ×0 files · ×0 uses

```ts
export type FailureCause
```

`environment`: the worktree, a hook, or a gate that ended with `INFRA_EXIT`; the proof says nothing about the commit.

<a id="interface-ProofDeclaration"></a>

**`ProofDeclaration`** · `packages/agent-factory/src/central-worktree/proof.ts:41-50` · interface · ×0 files · ×0 uses

```ts
export interface ProofDeclaration
```

<a id="interface-ProofOptions"></a>

**`ProofOptions`** · `packages/agent-factory/src/central-worktree/proof.ts:84-89` · interface · ×0 files · ×0 uses

```ts
export interface ProofOptions extends Partial<LandedCommits>
```

A lookup of `LandedCommits` left out: such a commit is proven like any other.

<a id="interface-ProofStep"></a>

**`ProofStep`** · `packages/agent-factory/src/central-worktree/proof.ts:55-61` · interface · ×0 files · ×0 uses

```ts
export interface ProofStep
```

<a id="interface-TargetGate"></a>

**`TargetGate`** · `packages/agent-factory/src/central-worktree/proof.ts:279` · type · ×0 files · ×0 uses

```ts
export type TargetGate
```
