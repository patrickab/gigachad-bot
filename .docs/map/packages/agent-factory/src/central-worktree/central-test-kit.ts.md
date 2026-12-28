# `packages/agent-factory/src/central-worktree/central-test-kit.ts`

Makes a central branch of any kind in a test's temporary repository, for rule cases that run against all three…

## Directory

- [`packages/agent-factory/src/central-worktree/`](../central-worktree.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/base-test-kit.ts`](../base/base-test-kit.ts.md)
- [`packages/agent-factory/src/base/config.ts`](../base/config.ts.md)
- [`packages/agent-factory/src/base/home.ts`](../base/home.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/central-worktree/central.ts`](central.ts.md)
- [`packages/agent-factory/src/central-worktree/fork.ts`](fork.ts.md)
- [`packages/agent-factory/src/central-worktree/land.ts`](land.ts.md)
- [`packages/agent-factory/src/plan/plan-store.ts`](../plan/plan-store.ts.md)
- [`packages/agent-factory/src/pool/pi-slots.ts`](../pool/pi-slots.ts.md)
- [`packages/agent-factory/src/task/core-test-kit.ts`](../task/core-test-kit.ts.md)
- [`packages/agent-factory/src/task/state.ts`](../task/state.ts.md)
- [`packages/agent-factory/src/wave/wave-declare.ts`](../wave/wave-declare.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)
- [`packages/agent-factory/src/wave/wave-test-kit.ts`](../wave/wave-test-kit.ts.md)
- [`packages/agent-factory/src/workspace/workspaces.ts`](../workspace/workspaces.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`COMMITS_REF`](#interface-COMMITS_REF) | constant | ×0 | ×0 | The ref a landing of `landingOf` keeps the branch's commits under. | `packages/agent-factory/src/central-worktree/central-test-kit.ts:142` |
| [`FORK_BRANCH`](#interface-FORK_BRANCH) | constant | ×0 | ×0 | The branch of the forks made by hand (`forkOf`); one of `makeCentral` has a name of its own. | `packages/agent-factory/src/central-worktree/central-test-kit.ts:85` |
| [`KINDS`](#interface-KINDS) | constant | ×0 | ×0 |  | `packages/agent-factory/src/central-worktree/central-test-kit.ts:30` |
| [`RecordedProofEnd`](#interface-RecordedProofEnd) | type | ×0 | ×0 | How a recorded proof ended: passed, failed by its gate or by its environment, or not at all (its runner is dead). | `packages/agent-factory/src/central-worktree/central-test-kit.ts:110` |
| [`branchExists`](#interface-branchExists) | constant | ×0 | ×0 |  | `packages/agent-factory/src/central-worktree/central-test-kit.ts:97` |
| [`commitOnCentral`](#interface-commitOnCentral) | function | ×0 | ×0 | Commits `file` onto the central branch and answers the commit; one without a central worktree is checked out for it… | `packages/agent-factory/src/central-worktree/central-test-kit.ts:70-80` |
| [`expectNothingLeft`](#interface-expectNothingLeft) | function | ×0 | ×0 |  | `packages/agent-factory/src/central-worktree/central-test-kit.ts:101-105` |
| [`forkOf`](#interface-forkOf) | constant | ×0 | ×0 |  | `packages/agent-factory/src/central-worktree/central-test-kit.ts:87-95` |
| [`heldSlots`](#interface-heldSlots) | constant | ×0 | ×0 |  | `packages/agent-factory/src/central-worktree/central-test-kit.ts:99` |
| [`isCheckedOut`](#interface-isCheckedOut) | constant | ×0 | ×0 |  | `packages/agent-factory/src/central-worktree/central-test-kit.ts:98` |
| [`landingOf`](#interface-landingOf) | function | ×0 | ×0 | What a kind would supply to land `central` as `feat: landed`, under the factory.yaml of its target. | `packages/agent-factory/src/central-worktree/central-test-kit.ts:161-173` |
| [`makeCentral`](#interface-makeCentral) | function | ×0 | ×0 | A new central branch at the tip of `target`, a branch of `repo` with a `factory.yaml`; its record is open. | `packages/agent-factory/src/central-worktree/central-test-kit.ts:33-43` |
| [`makeCentralWithWork`](#interface-makeCentralWithWork) | function | ×0 | ×0 | A central branch forked from `target` with two commits: `b.txt` and `c.txt`. | `packages/agent-factory/src/central-worktree/central-test-kit.ts:145-150` |
| [`makeWaveOfPlan`](#interface-makeWaveOfPlan) | constant | ×0 | ×0 | A new wave of `plan` on its branch. A sync run finds a plan only through the waves that name it. | `packages/agent-factory/src/central-worktree/central-test-kit.ts:57` |
| [`recordAsWaveMerge`](#interface-recordAsWaveMerge) | function | ×0 | ×0 | Records that a wave's merge produced `commitId`: a target's gate is green on it without a proof. | `packages/agent-factory/src/central-worktree/central-test-kit.ts:130-137` |
| [`recordProof`](#interface-recordProof) | function | ×0 | ×0 | Records a proof of `commitId` that ended as `end`, without running one; its id. | `packages/agent-factory/src/central-worktree/central-test-kit.ts:115-125` |

<a id="interface-COMMITS_REF"></a>

**`COMMITS_REF`** · `packages/agent-factory/src/central-worktree/central-test-kit.ts:142` · constant · ×0 files · ×0 uses

```ts
export const COMMITS_REF
```

The ref a landing of `landingOf` keeps the branch's commits under.

<a id="interface-FORK_BRANCH"></a>

**`FORK_BRANCH`** · `packages/agent-factory/src/central-worktree/central-test-kit.ts:85` · constant · ×0 files · ×0 uses

```ts
export const FORK_BRANCH
```

The branch of the forks made by hand (`forkOf`); one of `makeCentral` has a name of its own.

<a id="interface-KINDS"></a>

**`KINDS`** · `packages/agent-factory/src/central-worktree/central-test-kit.ts:30` · constant · ×0 files · ×0 uses

```ts
export const KINDS: readonly CentralKind[]
```

<a id="interface-RecordedProofEnd"></a>

**`RecordedProofEnd`** · `packages/agent-factory/src/central-worktree/central-test-kit.ts:110` · type · ×0 files · ×0 uses

```ts
export type RecordedProofEnd
```

How a recorded proof ended: passed, failed by its gate or by its environment, or not at all (its runner is dead).

<a id="interface-branchExists"></a>

**`branchExists`** · `packages/agent-factory/src/central-worktree/central-test-kit.ts:97` · constant · ×0 files · ×0 uses

```ts
export const branchExists
```

<a id="interface-commitOnCentral"></a>

**`commitOnCentral`** · `packages/agent-factory/src/central-worktree/central-test-kit.ts:70-80` · function · ×0 files · ×0 uses

```ts
export function commitOnCentral({ repo, branch, worktree }: CentralBranch, file: string, text: string): string
```

Commits `file` onto the central branch and answers the commit; one without a central worktree is checked out for it only.

<a id="interface-expectNothingLeft"></a>

**`expectNothingLeft`** · `packages/agent-factory/src/central-worktree/central-test-kit.ts:101-105` · function · ×0 files · ×0 uses

```ts
export async function expectNothingLeft(repo: string, branch = FORK_BRANCH): Promise<void>
```

<a id="interface-forkOf"></a>

**`forkOf`** · `packages/agent-factory/src/central-worktree/central-test-kit.ts:87-95` · constant · ×0 files · ×0 uses

```ts
export const forkOf
```

<a id="interface-heldSlots"></a>

**`heldSlots`** · `packages/agent-factory/src/central-worktree/central-test-kit.ts:99` · constant · ×0 files · ×0 uses

```ts
export const heldSlots
```

<a id="interface-isCheckedOut"></a>

**`isCheckedOut`** · `packages/agent-factory/src/central-worktree/central-test-kit.ts:98` · constant · ×0 files · ×0 uses

```ts
export const isCheckedOut
```

<a id="interface-landingOf"></a>

**`landingOf`** · `packages/agent-factory/src/central-worktree/central-test-kit.ts:161-173` · function · ×0 files · ×0 uses

```ts
export async function landingOf(central: CentralBranch): Promise<CentralLanding>
```

What a kind would supply to land `central` as `feat: landed`, under the factory.yaml of its target.

<a id="interface-makeCentral"></a>

**`makeCentral`** · `packages/agent-factory/src/central-worktree/central-test-kit.ts:33-43` · function · ×0 files · ×0 uses

```ts
export async function makeCentral(kind: CentralKind, repo: string, target = "main"): Promise<CentralBranch>
```

A new central branch at the tip of `target`, a branch of `repo` with a `factory.yaml`; its record is open.

<a id="interface-makeCentralWithWork"></a>

**`makeCentralWithWork`** · `packages/agent-factory/src/central-worktree/central-test-kit.ts:145-150` · function · ×0 files · ×0 uses

```ts
export async function makeCentralWithWork(kind: CentralKind, repo: string, target = "main"): Promise<CentralBranch>
```

A central branch forked from `target` with two commits: `b.txt` and `c.txt`.

<a id="interface-makeWaveOfPlan"></a>

**`makeWaveOfPlan`** · `packages/agent-factory/src/central-worktree/central-test-kit.ts:57` · constant · ×0 files · ×0 uses

```ts
export const makeWaveOfPlan
```

A new wave of `plan` on its branch. A sync run finds a plan only through the waves that name it.

<a id="interface-recordAsWaveMerge"></a>

**`recordAsWaveMerge`** · `packages/agent-factory/src/central-worktree/central-test-kit.ts:130-137` · function · ×0 files · ×0 uses

```ts
export async function recordAsWaveMerge(repo: string, commitId: string): Promise<void>
```

Records that a wave's merge produced `commitId`: a target's gate is green on it without a proof.

<a id="interface-recordProof"></a>

**`recordProof`** · `packages/agent-factory/src/central-worktree/central-test-kit.ts:115-125` · function · ×0 files · ×0 uses

```ts
export async function recordProof(repo: string, commitId: string, end: RecordedProofEnd): Promise<string>
```

Records a proof of `commitId` that ended as `end`, without running one; its id.
