# `packages/agent-factory/src/wave/gates-prove.ts`

Runs a branch tip's merge checks in the background to prove the branch is green before waves build or land on it.
Entry: Background process that runs one gate proof, started with the proof's id

Such a run is called a gate proof. It tells whether a target branch holds before a wave is built on it, so a failure that was already there is not blamed on the wave. A proof starts on request or because a wave, a plan's landing, the sync of a moved target or the full run after a workspace's landing needs one; when it ends, it wakes the waves and plans that waited for it.

Consumes:
- The merge_gates, gates queue and hooks.after_create of the factory.yaml at the proven commit
- The detached-job lifecycle: a proof without an end is running while its runner holds its lock, otherwise interrupted
- The waves' records, for who waits for a proof, who is blocked by gates and which commits a wave merge produced
- A plan's cross-repository dependencies, stored with the declaration and linked into the worktree before the gates

Provides:
- A view of each proof: passed, flaky, failing or running, with its steps, the failing step's output tail and the path of the longer output kept of it
- A shared proof per commit: a passed, flaky or running one is reused, a new one starts only when there is none; a proof started on request (gates.prove) is a new one whatever exists
- Whether a commit needs a proof at all: not when it has no merge gates or when the merge of a wave last written to within 24 hours produced it
- Whether a failure is the gate's or the environment's; an environment failure says nothing about the commit

Invariants:
- The gates run in full: FACTORY_BASE and FACTORY_CHANGED are not set
- The proof's worktree is removed before the end is recorded; a removal that fails is logged and the end is recorded all the same
- A runner stopped by a signal records no end, so the proof reads as interrupted
- Shared proofs of one commit are started under a lock per commit, so simultaneous callers share one proof; a proof started on request takes no such lock
- Any end wakes the waves waiting for this proof and one ended wave, last written to within 24 hours, per plan whose central branch it proved; only a passing end also wakes waves blocked by gates and syncs the worktrees that land on the branch

State:
- proofs/ in the factory home: per proof an append-only record, a runner lock, a log and, after a failure, the end of the failing step's output (up to 64,000 characters)
- A temporary detached worktree per proof, named proof- plus the first 8 characters of its id

Facts:
- The failure cause is derived from the stored steps, never stored, so proofs of older releases tell it too
- A gate that ends with the environment exit code counts as an environment failure unless it was killed
- A flaky proof counts as passing for its waiters; a failing step is rerun once, except after the environment exit code, a kill, or when its output says it reran its failures itself
- A worktree that an interrupted proof's runner did not remove itself stays until the next proof in the same repository starts and removes it
- Pokes to blocked waves are sent without checking their target: only the wave's own runner knows whether it descends from the proven branch
- A failed poke is only logged

## Directory

- [`packages/agent-factory/src/wave/`](../wave.md)

## Imports

- [`packages/agent-factory/src/base/config.ts`](../base/config.ts.md)
- [`packages/agent-factory/src/base/dependency-checkouts.ts`](../base/dependency-checkouts.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/job.ts`](../base/job.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](../base/lock.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](../base/settings.ts.md)
- [`packages/agent-factory/src/base/spawn.ts`](../base/spawn.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/pool/pi-slots-folder.ts`](../pool/pi-slots-folder.ts.md)
- [`packages/agent-factory/src/task/gates.ts`](../task/gates.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/task/state.ts`](../task/state.ts.md)
- [`packages/agent-factory/src/task/target-moved.ts`](../task/target-moved.ts.md)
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
- [`packages/agent-factory/src/workspace/workspace-full-run.ts`](../workspace/workspace-full-run.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ProofView`](#interface-ProofView) | interface | ×6 | ×9 |  | `packages/agent-factory/src/wave/gates-prove.ts:63-73` |
| [`proofView`](#interface-proofView) | function | ×6 | ×7 |  | `packages/agent-factory/src/wave/gates-prove.ts:121-123` |
| [`baseProof`](#interface-baseProof) | function | ×4 | ×4 | The proof the tasks of a wave on `commit` wait for, null when the tip is known green without one: it has no… | `packages/agent-factory/src/wave/gates-prove.ts:215-218` |
| [`proofRests`](#interface-proofRests) | function | ×3 | ×3 | It ends no more by itself: ended, or interrupted. | `packages/agent-factory/src/wave/gates-prove.ts:158-160` |
| [`proofNeedsAttention`](#interface-proofNeedsAttention) | function | ×2 | ×3 | It waits for the supervisor: `failing` or interrupted. | `packages/agent-factory/src/wave/gates-prove.ts:163-165` |
| [`redProof`](#interface-redProof) | function | ×2 | ×2 | The latest failing proof of `commit` in `repo` while no proof of it passed or runs (`baseProof` would start one). | `packages/agent-factory/src/wave/gates-prove.ts:259-263` |
| [`failingProof`](#interface-failingProof) | function | ×1 | ×1 | The latest failing proof of `commit` in `repo`, if one ended. | `packages/agent-factory/src/wave/gates-prove.ts:254-256` |
| [`findProof`](#interface-findProof) | function | ×1 | ×1 | The proof whose id is `id` or starts with it. | `packages/agent-factory/src/wave/gates-prove.ts:153-155` |
| [`needsProof`](#interface-needsProof) | function | ×1 | ×1 | Whether only a proof tells that `commit` is green: it has `merge_gates` and no wave's merge produced it. | `packages/agent-factory/src/wave/gates-prove.ts:228-232` |
| [`proofsDir`](#interface-proofsDir) | function | ×1 | ×1 |  | `packages/agent-factory/src/wave/gates-prove.ts:77-79` |
| [`proofsOf`](#interface-proofsOf) | function | ×1 | ×1 | The views of the proofs Pi session `origin` declared. | `packages/agent-factory/src/wave/gates-prove.ts:168-170` |
| [`proofsOfCommit`](#interface-proofsOfCommit) | function | ×1 | ×1 |  | `packages/agent-factory/src/wave/gates-prove.ts:243-246` |
| [`proveBranch`](#interface-proveBranch) | function | ×1 | ×1 | `gates.prove`: a proof of `branch`'s tip in `repo` started; answers its view. | `packages/agent-factory/src/wave/gates-prove.ts:204-208` |
| [`sharedProof`](#interface-sharedProof) | function | ×1 | ×1 | The passed, flaky or running proof of `commit`, else a new one (`startProof`); one lock per commit, so callers at the… | `packages/agent-factory/src/wave/gates-prove.ts:221-225` |
| [`usableProof`](#interface-usableProof) | function | ×1 | ×1 | A passed, flaky or running proof of `commit`; null when there is none. | `packages/agent-factory/src/wave/gates-prove.ts:235-241` |
| [`FailureCause`](#interface-FailureCause) | type | ×0 | ×0 | `environment`: the worktree, a hook, or a gate that ended with `INFRA_EXIT`; the proof says nothing about the commit. | `packages/agent-factory/src/wave/gates-prove.ts:53` |
| [`ProofDeclaration`](#interface-ProofDeclaration) | interface | ×0 | ×0 |  | `packages/agent-factory/src/wave/gates-prove.ts:41-50` |
| [`ProofState`](#interface-ProofState) | type | ×0 | ×0 |  | `packages/agent-factory/src/wave/gates-prove.ts:39` |
| [`ProofStep`](#interface-ProofStep) | interface | ×0 | ×0 |  | `packages/agent-factory/src/wave/gates-prove.ts:55-61` |
| [`failingLogPath`](#interface-failingLogPath) | constant | ×0 | ×0 |  | `packages/agent-factory/src/wave/gates-prove.ts:82` |
| [`runProof`](#interface-runProof) | function | ×0 | ×0 | Runs proof `id`: worktree, `after_create`, `merge_gates`, then removes the worktree and records the end. A runner… | `packages/agent-factory/src/wave/gates-prove.ts:275-335` |
| [`startProof`](#interface-startProof) | function | ×0 | ×0 | Starts a proof of `branch`'s tip `commit` in `repo` whose worktree links `dependencies` (null: none); its runner pokes… | `packages/agent-factory/src/wave/gates-prove.ts:187-201` |

<a id="interface-ProofView"></a>

**`ProofView`** · `packages/agent-factory/src/wave/gates-prove.ts:63-73` · interface · ×6 files · ×9 uses

```ts
export interface ProofView extends ProofDeclaration
```

<a id="interface-proofView"></a>

**`proofView`** · `packages/agent-factory/src/wave/gates-prove.ts:121-123` · function · ×6 files · ×7 uses

```ts
export async function proofView(id: string): Promise<ProofView>
```

<a id="interface-baseProof"></a>

**`baseProof`** · `packages/agent-factory/src/wave/gates-prove.ts:215-218` · function · ×4 files · ×4 uses

```ts
export async function baseProof(repo: string, branch: string, commit: string, origin: string | null, dependencies: SlotDependencies | null, env: RunnerEnv): Promise<string | null>
```

The proof the tasks of a wave on `commit` wait for, null when the tip is known green without one: it has no
`merge_gates`, or a wave's merge produced it. A passed, flaky or running proof of the tip is reused, else one starts
with `dependencies` linked into its worktree (null: none).

<a id="interface-proofRests"></a>

**`proofRests`** · `packages/agent-factory/src/wave/gates-prove.ts:158-160` · function · ×3 files · ×3 uses

```ts
export function proofRests(view: ProofView): boolean
```

It ends no more by itself: ended, or interrupted.

<a id="interface-proofNeedsAttention"></a>

**`proofNeedsAttention`** · `packages/agent-factory/src/wave/gates-prove.ts:163-165` · function · ×2 files · ×3 uses

```ts
export function proofNeedsAttention(view: ProofView): boolean
```

It waits for the supervisor: `failing` or interrupted.

<a id="interface-redProof"></a>

**`redProof`** · `packages/agent-factory/src/wave/gates-prove.ts:259-263` · function · ×2 files · ×2 uses

```ts
export async function redProof(repo: string, commit: string): Promise<ProofView | undefined>
```

The latest failing proof of `commit` in `repo` while no proof of it passed or runs (`baseProof` would start one).

<a id="interface-failingProof"></a>

**`failingProof`** · `packages/agent-factory/src/wave/gates-prove.ts:254-256` · function · ×1 files · ×1 uses

```ts
export async function failingProof(repo: string, commit: string): Promise<ProofView | undefined>
```

The latest failing proof of `commit` in `repo`, if one ended.

<a id="interface-findProof"></a>

**`findProof`** · `packages/agent-factory/src/wave/gates-prove.ts:153-155` · function · ×1 files · ×1 uses

```ts
export async function findProof(id: string): Promise<string>
```

The proof whose id is `id` or starts with it.

<a id="interface-needsProof"></a>

**`needsProof`** · `packages/agent-factory/src/wave/gates-prove.ts:228-232` · function · ×1 files · ×1 uses

```ts
export async function needsProof(repo: string, commit: string): Promise<boolean>
```

Whether only a proof tells that `commit` is green: it has `merge_gates` and no wave's merge produced it.

<a id="interface-proofsDir"></a>

**`proofsDir`** · `packages/agent-factory/src/wave/gates-prove.ts:77-79` · function · ×1 files · ×1 uses

```ts
export function proofsDir(): string
```

<a id="interface-proofsOf"></a>

**`proofsOf`** · `packages/agent-factory/src/wave/gates-prove.ts:168-170` · function · ×1 files · ×1 uses

```ts
export async function proofsOf(origin: string): Promise<ProofView[]>
```

The views of the proofs Pi session `origin` declared.

<a id="interface-proofsOfCommit"></a>

**`proofsOfCommit`** · `packages/agent-factory/src/wave/gates-prove.ts:243-246` · function · ×1 files · ×1 uses

```ts
export async function proofsOfCommit(repo: string, commit: string): Promise<ProofView[]>
```

<a id="interface-proveBranch"></a>

**`proveBranch`** · `packages/agent-factory/src/wave/gates-prove.ts:204-208` · function · ×1 files · ×1 uses

```ts
export async function proveBranch(repo: string, branch: string, origin: string | null, env: RunnerEnv): Promise<ProofView>
```

`gates.prove`: a proof of `branch`'s tip in `repo` started; answers its view.

<a id="interface-sharedProof"></a>

**`sharedProof`** · `packages/agent-factory/src/wave/gates-prove.ts:221-225` · function · ×1 files · ×1 uses

```ts
export async function sharedProof(...[repo, branch, commit, ...start]: Parameters<typeof startProof>): Promise<string>
```

The passed, flaky or running proof of `commit`, else a new one (`startProof`); one lock per commit, so callers at the same moment share it.

<a id="interface-usableProof"></a>

**`usableProof`** · `packages/agent-factory/src/wave/gates-prove.ts:235-241` · function · ×1 files · ×1 uses

```ts
export async function usableProof(repo: string, commit: string): Promise<string | null>
```

A passed, flaky or running proof of `commit`; null when there is none.

<a id="interface-FailureCause"></a>

**`FailureCause`** · `packages/agent-factory/src/wave/gates-prove.ts:53` · type · ×0 files · ×0 uses

```ts
export type FailureCause
```

`environment`: the worktree, a hook, or a gate that ended with `INFRA_EXIT`; the proof says nothing about the commit.

<a id="interface-ProofDeclaration"></a>

**`ProofDeclaration`** · `packages/agent-factory/src/wave/gates-prove.ts:41-50` · interface · ×0 files · ×0 uses

```ts
export interface ProofDeclaration
```

<a id="interface-ProofState"></a>

**`ProofState`** · `packages/agent-factory/src/wave/gates-prove.ts:39` · type · ×0 files · ×0 uses

```ts
export type ProofState
```

<a id="interface-ProofStep"></a>

**`ProofStep`** · `packages/agent-factory/src/wave/gates-prove.ts:55-61` · interface · ×0 files · ×0 uses

```ts
export interface ProofStep
```

<a id="interface-failingLogPath"></a>

**`failingLogPath`** · `packages/agent-factory/src/wave/gates-prove.ts:82` · constant · ×0 files · ×0 uses

```ts
export const failingLogPath
```

<a id="interface-runProof"></a>

**`runProof`** · `packages/agent-factory/src/wave/gates-prove.ts:275-335` · function · ×0 files · ×0 uses

```ts
export async function runProof(id: string): Promise<void>
```

Runs proof `id`: worktree, `after_create`, `merge_gates`, then removes the worktree and records the end. A runner
stopped by a signal records no end: the proof reads as interrupted.

<a id="interface-startProof"></a>

**`startProof`** · `packages/agent-factory/src/wave/gates-prove.ts:187-201` · function · ×0 files · ×0 uses

```ts
export async function startProof(repo: string, branch: string, commit: string, origin: string | null, dependencies: SlotDependencies | null, env: RunnerEnv, id: string = crypto.randomUUID()): Promise<string>
```

Starts a proof of `branch`'s tip `commit` in `repo` whose worktree links `dependencies` (null: none); its runner pokes
the waves waiting for it when it ends. A caller that names the proof before it starts gives its `id`.
