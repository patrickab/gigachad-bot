# `packages/agent-factory/src/wave/gates-prove.ts`

The gate proof: `merge_gates` of a branch's `factory.yaml` run on its tip in a worktree of its own, in the background,…

## Directory

- [`packages/agent-factory/src/wave/`](../wave.md)

## Imports

- [`packages/agent-factory/src/base/config.ts`](../base/config.ts.md)
- [`packages/agent-factory/src/base/dependency-checkouts.ts`](../base/dependency-checkouts.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/job.ts`](../base/job.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](../base/settings.ts.md)
- [`packages/agent-factory/src/base/spawn.ts`](../base/spawn.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/pool/pi-slots-folder.ts`](../pool/pi-slots-folder.ts.md)
- [`packages/agent-factory/src/task/gates.ts`](../task/gates.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](wave-store.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-gates.ts`](../actions/actions-gates.ts.md)
- [`packages/agent-factory/src/notify/notice-look.ts`](../notify/notice-look.ts.md)
- [`packages/agent-factory/src/plan/plan-landing.ts`](../plan/plan-landing.ts.md)
- [`packages/agent-factory/src/plan/sync-facts.ts`](../plan/sync-facts.ts.md)
- [`packages/agent-factory/src/views/cards.ts`](../views/cards.ts.md)
- [`packages/agent-factory/src/views/view-fixtures.ts`](../views/view-fixtures.ts.md)
- [`packages/agent-factory/src/wave/review-each.ts`](review-each.ts.md)
- [`packages/agent-factory/src/wave/wave-declare.ts`](wave-declare.ts.md)
- [`packages/agent-factory/src/wave/wave-proof-gate.ts`](wave-proof-gate.ts.md)
- [`packages/agent-factory/src/wave/wave-retry.ts`](wave-retry.ts.md)
- [`packages/agent-factory/src/wave/wave-wait.ts`](wave-wait.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ProofView`](#interface-ProofView) | interface | ×5 | ×7 |  | `packages/agent-factory/src/wave/gates-prove.ts:54-64` |
| [`proofView`](#interface-proofView) | function | ×5 | ×6 |  | `packages/agent-factory/src/wave/gates-prove.ts:112-114` |
| [`baseProof`](#interface-baseProof) | function | ×4 | ×4 | The proof the tasks of a wave on `commit` wait for, null when the tip is known green without one: it has no… | `packages/agent-factory/src/wave/gates-prove.ts:200-203` |
| [`proofNeedsAttention`](#interface-proofNeedsAttention) | function | ×2 | ×3 | It waits for the supervisor: `failing` or interrupted. | `packages/agent-factory/src/wave/gates-prove.ts:147-149` |
| [`proofRests`](#interface-proofRests) | function | ×2 | ×2 | It ends no more by itself: ended, or interrupted. | `packages/agent-factory/src/wave/gates-prove.ts:142-144` |
| [`redProof`](#interface-redProof) | function | ×2 | ×2 | The latest failing proof of `commit` in `repo` while no proof of it passed or runs (`baseProof` would start one). | `packages/agent-factory/src/wave/gates-prove.ts:237-241` |
| [`failingProof`](#interface-failingProof) | function | ×1 | ×1 | The latest failing proof of `commit` in `repo`, if one ended. | `packages/agent-factory/src/wave/gates-prove.ts:232-234` |
| [`findProof`](#interface-findProof) | function | ×1 | ×1 | The proof whose id is `id` or starts with it. | `packages/agent-factory/src/wave/gates-prove.ts:137-139` |
| [`needsProof`](#interface-needsProof) | function | ×1 | ×1 | Whether only a proof tells that `commit` is green: it has `merge_gates` and no wave's merge produced it. | `packages/agent-factory/src/wave/gates-prove.ts:206-210` |
| [`proofsDir`](#interface-proofsDir) | function | ×1 | ×1 |  | `packages/agent-factory/src/wave/gates-prove.ts:68-70` |
| [`proofsOf`](#interface-proofsOf) | function | ×1 | ×1 | The views of the proofs Pi session `origin` declared. | `packages/agent-factory/src/wave/gates-prove.ts:152-154` |
| [`proofsOfCommit`](#interface-proofsOfCommit) | function | ×1 | ×1 |  | `packages/agent-factory/src/wave/gates-prove.ts:221-224` |
| [`proveBranch`](#interface-proveBranch) | function | ×1 | ×1 | `gates.prove`: a proof of `branch`'s tip in `repo` started; answers its view. | `packages/agent-factory/src/wave/gates-prove.ts:189-193` |
| [`usableProof`](#interface-usableProof) | function | ×1 | ×1 | A passed, flaky or running proof of `commit`; null when there is none. | `packages/agent-factory/src/wave/gates-prove.ts:213-219` |
| [`ProofDeclaration`](#interface-ProofDeclaration) | interface | ×0 | ×0 |  | `packages/agent-factory/src/wave/gates-prove.ts:35-44` |
| [`ProofState`](#interface-ProofState) | type | ×0 | ×0 |  | `packages/agent-factory/src/wave/gates-prove.ts:33` |
| [`ProofStep`](#interface-ProofStep) | interface | ×0 | ×0 |  | `packages/agent-factory/src/wave/gates-prove.ts:46-52` |
| [`failingLogPath`](#interface-failingLogPath) | constant | ×0 | ×0 |  | `packages/agent-factory/src/wave/gates-prove.ts:73` |
| [`runProof`](#interface-runProof) | function | ×0 | ×0 | Runs proof `id`: worktree, `after_create`, `merge_gates`, then removes the worktree and records the end. A runner… | `packages/agent-factory/src/wave/gates-prove.ts:253-312` |
| [`startProof`](#interface-startProof) | function | ×0 | ×0 | Starts a proof of `branch`'s tip `commit` in `repo` whose worktree links `dependencies` (null: none); its runner pokes… | `packages/agent-factory/src/wave/gates-prove.ts:171-186` |

<a id="interface-ProofView"></a>

**`ProofView`** · `packages/agent-factory/src/wave/gates-prove.ts:54-64` · interface · ×5 files · ×7 uses

```ts
export interface ProofView extends ProofDeclaration
```

<a id="interface-proofView"></a>

**`proofView`** · `packages/agent-factory/src/wave/gates-prove.ts:112-114` · function · ×5 files · ×6 uses

```ts
export async function proofView(id: string): Promise<ProofView>
```

<a id="interface-baseProof"></a>

**`baseProof`** · `packages/agent-factory/src/wave/gates-prove.ts:200-203` · function · ×4 files · ×4 uses

```ts
export async function baseProof(repo: string, branch: string, commit: string, origin: string | null, dependencies: SlotDependencies | null, env: RunnerEnv): Promise<string | null>
```

The proof the tasks of a wave on `commit` wait for, null when the tip is known green without one: it has no
`merge_gates`, or a wave's merge produced it. A passed, flaky or running proof of the tip is reused, else one starts
with `dependencies` linked into its worktree (null: none).

<a id="interface-proofNeedsAttention"></a>

**`proofNeedsAttention`** · `packages/agent-factory/src/wave/gates-prove.ts:147-149` · function · ×2 files · ×3 uses

```ts
export function proofNeedsAttention(view: ProofView): boolean
```

It waits for the supervisor: `failing` or interrupted.

<a id="interface-proofRests"></a>

**`proofRests`** · `packages/agent-factory/src/wave/gates-prove.ts:142-144` · function · ×2 files · ×2 uses

```ts
export function proofRests(view: ProofView): boolean
```

It ends no more by itself: ended, or interrupted.

<a id="interface-redProof"></a>

**`redProof`** · `packages/agent-factory/src/wave/gates-prove.ts:237-241` · function · ×2 files · ×2 uses

```ts
export async function redProof(repo: string, commit: string): Promise<ProofView | undefined>
```

The latest failing proof of `commit` in `repo` while no proof of it passed or runs (`baseProof` would start one).

<a id="interface-failingProof"></a>

**`failingProof`** · `packages/agent-factory/src/wave/gates-prove.ts:232-234` · function · ×1 files · ×1 uses

```ts
export async function failingProof(repo: string, commit: string): Promise<ProofView | undefined>
```

The latest failing proof of `commit` in `repo`, if one ended.

<a id="interface-findProof"></a>

**`findProof`** · `packages/agent-factory/src/wave/gates-prove.ts:137-139` · function · ×1 files · ×1 uses

```ts
export async function findProof(id: string): Promise<string>
```

The proof whose id is `id` or starts with it.

<a id="interface-needsProof"></a>

**`needsProof`** · `packages/agent-factory/src/wave/gates-prove.ts:206-210` · function · ×1 files · ×1 uses

```ts
export async function needsProof(repo: string, commit: string): Promise<boolean>
```

Whether only a proof tells that `commit` is green: it has `merge_gates` and no wave's merge produced it.

<a id="interface-proofsDir"></a>

**`proofsDir`** · `packages/agent-factory/src/wave/gates-prove.ts:68-70` · function · ×1 files · ×1 uses

```ts
export function proofsDir(): string
```

<a id="interface-proofsOf"></a>

**`proofsOf`** · `packages/agent-factory/src/wave/gates-prove.ts:152-154` · function · ×1 files · ×1 uses

```ts
export async function proofsOf(origin: string): Promise<ProofView[]>
```

The views of the proofs Pi session `origin` declared.

<a id="interface-proofsOfCommit"></a>

**`proofsOfCommit`** · `packages/agent-factory/src/wave/gates-prove.ts:221-224` · function · ×1 files · ×1 uses

```ts
export async function proofsOfCommit(repo: string, commit: string): Promise<ProofView[]>
```

<a id="interface-proveBranch"></a>

**`proveBranch`** · `packages/agent-factory/src/wave/gates-prove.ts:189-193` · function · ×1 files · ×1 uses

```ts
export async function proveBranch(repo: string, branch: string, origin: string | null, env: RunnerEnv): Promise<ProofView>
```

`gates.prove`: a proof of `branch`'s tip in `repo` started; answers its view.

<a id="interface-usableProof"></a>

**`usableProof`** · `packages/agent-factory/src/wave/gates-prove.ts:213-219` · function · ×1 files · ×1 uses

```ts
export async function usableProof(repo: string, commit: string): Promise<string | null>
```

A passed, flaky or running proof of `commit`; null when there is none.

<a id="interface-ProofDeclaration"></a>

**`ProofDeclaration`** · `packages/agent-factory/src/wave/gates-prove.ts:35-44` · interface · ×0 files · ×0 uses

```ts
export interface ProofDeclaration
```

<a id="interface-ProofState"></a>

**`ProofState`** · `packages/agent-factory/src/wave/gates-prove.ts:33` · type · ×0 files · ×0 uses

```ts
export type ProofState
```

<a id="interface-ProofStep"></a>

**`ProofStep`** · `packages/agent-factory/src/wave/gates-prove.ts:46-52` · interface · ×0 files · ×0 uses

```ts
export interface ProofStep
```

<a id="interface-failingLogPath"></a>

**`failingLogPath`** · `packages/agent-factory/src/wave/gates-prove.ts:73` · constant · ×0 files · ×0 uses

```ts
export const failingLogPath
```

<a id="interface-runProof"></a>

**`runProof`** · `packages/agent-factory/src/wave/gates-prove.ts:253-312` · function · ×0 files · ×0 uses

```ts
export async function runProof(id: string): Promise<void>
```

Runs proof `id`: worktree, `after_create`, `merge_gates`, then removes the worktree and records the end. A runner
stopped by a signal records no end: the proof reads as interrupted.

<a id="interface-startProof"></a>

**`startProof`** · `packages/agent-factory/src/wave/gates-prove.ts:171-186` · function · ×0 files · ×0 uses

```ts
export async function startProof(repo: string, branch: string, commit: string, origin: string | null, dependencies: SlotDependencies | null, env: RunnerEnv): Promise<string>
```

Starts a proof of `branch`'s tip `commit` in `repo` whose worktree links `dependencies` (null: none); its runner pokes
the waves waiting for it when it ends.
