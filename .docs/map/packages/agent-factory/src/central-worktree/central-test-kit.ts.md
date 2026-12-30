# `packages/agent-factory/src/central-worktree/central-test-kit.ts`

Test kit that sets up central branches of all three kinds, recorded proofs and checkouts in a temporary repository.

A central branch is the git branch where a plan, a wave or a workspace (kind `chat`) collects work. The kit lets one rule case run against all three kinds, and gives tests what forking, syncing, landing and a recorded gate proof need.

Consumes:
- Each kind's real record and its own builder of the central branch, so that a wrong builder fails the cases
- The temporary case folder and repository templates of the core test kit

Provides:
- An open central branch of any kind, with commits on it, and the input a kind would supply to land it
- Gate proofs and wave merges recorded without running anything
- A repository with a coder's worktree for the cases of a worktree sync

Invariants:
- It is called inside tests of a file that set up `useCoreFixture()`, whose hooks remove what was made (stated in the header)

Facts:
- A wave is written into the wave store and not started: `waves.start` would run its runner beside the test
- A recorded proof is written with a copy of the proof record's fields, which has to stay in step with `proof.ts`
- A plan forks from the checked-out branch, so the kit checks the target out in the repository meanwhile, even when a worktree holds it
- A sync run finds a plan only through waves that name it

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
| [`CHECKOUT_TASK`](#interface-CHECKOUT_TASK) | constant | ×0 | ×0 |  | `packages/agent-factory/src/central-worktree/central-test-kit.ts:146` |
| [`FORK_BRANCH`](#interface-FORK_BRANCH) | constant | ×0 | ×0 | The branch of the forks made by hand (`forkOf`); one of `makeCentral` has a name of its own. | `packages/agent-factory/src/central-worktree/central-test-kit.ts:87` |
| [`KINDS`](#interface-KINDS) | constant | ×0 | ×0 |  | `packages/agent-factory/src/central-worktree/central-test-kit.ts:32` |
| [`RecordedProofEnd`](#interface-RecordedProofEnd) | type | ×0 | ×0 | How a recorded proof ended: passed, failed by its gate or by its environment, or not at all (its runner is dead). | `packages/agent-factory/src/central-worktree/central-test-kit.ts:115` |
| [`branchExists`](#interface-branchExists) | constant | ×0 | ×0 |  | `packages/agent-factory/src/central-worktree/central-test-kit.ts:102` |
| [`commitOnCentral`](#interface-commitOnCentral) | function | ×0 | ×0 | Commits `file` onto the central branch and answers the commit; one without a central worktree is checked out for it… | `packages/agent-factory/src/central-worktree/central-test-kit.ts:72-82` |
| [`commitOnMain`](#interface-commitOnMain) | constant | ×0 | ×0 | Commits `file` onto the `main` checked out in `repo` and answers the commit. | `packages/agent-factory/src/central-worktree/central-test-kit.ts:160` |
| [`expectNothingLeft`](#interface-expectNothingLeft) | function | ×0 | ×0 |  | `packages/agent-factory/src/central-worktree/central-test-kit.ts:106-110` |
| [`forkOf`](#interface-forkOf) | constant | ×0 | ×0 |  | `packages/agent-factory/src/central-worktree/central-test-kit.ts:89-97` |
| [`heldSlots`](#interface-heldSlots) | constant | ×0 | ×0 |  | `packages/agent-factory/src/central-worktree/central-test-kit.ts:104` |
| [`isCheckedOut`](#interface-isCheckedOut) | constant | ×0 | ×0 |  | `packages/agent-factory/src/central-worktree/central-test-kit.ts:103` |
| [`landingOf`](#interface-landingOf) | function | ×0 | ×0 | What a kind would supply to land `central` as `feat: landed`, under the factory.yaml of its target. | `packages/agent-factory/src/central-worktree/central-test-kit.ts:187-199` |
| [`makeCentral`](#interface-makeCentral) | function | ×0 | ×0 | A new central branch at the tip of `target`, a branch of `repo` with a `factory.yaml`; its record is open. | `packages/agent-factory/src/central-worktree/central-test-kit.ts:35-45` |
| [`makeCentralWithWork`](#interface-makeCentralWithWork) | function | ×0 | ×0 | A central branch forked from `target` with two commits: `b.txt` and `c.txt`. | `packages/agent-factory/src/central-worktree/central-test-kit.ts:165-167` |
| [`makeTaskCheckout`](#interface-makeTaskCheckout) | function | ×0 | ×0 | A repo on `main` holding `README.md` and `other.txt`, and a worktree on `CHECKOUT_TASK`'s branch off it. | `packages/agent-factory/src/central-worktree/central-test-kit.ts:149-157` |
| [`makeWaveOfPlan`](#interface-makeWaveOfPlan) | constant | ×0 | ×0 | A new wave of `plan` on its branch. A sync run finds a plan only through the waves that name it. | `packages/agent-factory/src/central-worktree/central-test-kit.ts:59` |
| [`makeWaveOfPlanWithWork`](#interface-makeWaveOfPlanWithWork) | constant | ×0 | ×0 | A wave of the new plan `plan` with the two commits of `makeCentralWithWork`. | `packages/agent-factory/src/central-worktree/central-test-kit.ts:170` |
| [`recordAsWaveMerge`](#interface-recordAsWaveMerge) | function | ×0 | ×0 | Records that a wave's merge produced `commitId`: a target's gate is green on it without a proof. | `packages/agent-factory/src/central-worktree/central-test-kit.ts:135-142` |
| [`recordProof`](#interface-recordProof) | function | ×0 | ×0 | Records a proof of `commitId` that ended as `end`, without running one; its id. | `packages/agent-factory/src/central-worktree/central-test-kit.ts:120-130` |
| [`recordedFork`](#interface-recordedFork) | constant | ×0 | ×0 | Makes `fork` with a record step that succeeds; answers the branch the step was given. | `packages/agent-factory/src/central-worktree/central-test-kit.ts:100` |

<a id="interface-CHECKOUT_TASK"></a>

**`CHECKOUT_TASK`** · `packages/agent-factory/src/central-worktree/central-test-kit.ts:146` · constant · ×0 files · ×0 uses

```ts
export const CHECKOUT_TASK
```

<a id="interface-FORK_BRANCH"></a>

**`FORK_BRANCH`** · `packages/agent-factory/src/central-worktree/central-test-kit.ts:87` · constant · ×0 files · ×0 uses

```ts
export const FORK_BRANCH
```

The branch of the forks made by hand (`forkOf`); one of `makeCentral` has a name of its own.

<a id="interface-KINDS"></a>

**`KINDS`** · `packages/agent-factory/src/central-worktree/central-test-kit.ts:32` · constant · ×0 files · ×0 uses

```ts
export const KINDS: readonly CentralKind[]
```

<a id="interface-RecordedProofEnd"></a>

**`RecordedProofEnd`** · `packages/agent-factory/src/central-worktree/central-test-kit.ts:115` · type · ×0 files · ×0 uses

```ts
export type RecordedProofEnd
```

How a recorded proof ended: passed, failed by its gate or by its environment, or not at all (its runner is dead).

<a id="interface-branchExists"></a>

**`branchExists`** · `packages/agent-factory/src/central-worktree/central-test-kit.ts:102` · constant · ×0 files · ×0 uses

```ts
export const branchExists
```

<a id="interface-commitOnCentral"></a>

**`commitOnCentral`** · `packages/agent-factory/src/central-worktree/central-test-kit.ts:72-82` · function · ×0 files · ×0 uses

```ts
export function commitOnCentral({ repo, branch, worktree }: CentralBranch, file: string, text: string): string
```

Commits `file` onto the central branch and answers the commit; one without a central worktree is checked out for it only.

<a id="interface-commitOnMain"></a>

**`commitOnMain`** · `packages/agent-factory/src/central-worktree/central-test-kit.ts:160` · constant · ×0 files · ×0 uses

```ts
export const commitOnMain
```

Commits `file` onto the `main` checked out in `repo` and answers the commit.

<a id="interface-expectNothingLeft"></a>

**`expectNothingLeft`** · `packages/agent-factory/src/central-worktree/central-test-kit.ts:106-110` · function · ×0 files · ×0 uses

```ts
export async function expectNothingLeft(repo: string, branch = FORK_BRANCH): Promise<void>
```

<a id="interface-forkOf"></a>

**`forkOf`** · `packages/agent-factory/src/central-worktree/central-test-kit.ts:89-97` · constant · ×0 files · ×0 uses

```ts
export const forkOf
```

<a id="interface-heldSlots"></a>

**`heldSlots`** · `packages/agent-factory/src/central-worktree/central-test-kit.ts:104` · constant · ×0 files · ×0 uses

```ts
export const heldSlots
```

<a id="interface-isCheckedOut"></a>

**`isCheckedOut`** · `packages/agent-factory/src/central-worktree/central-test-kit.ts:103` · constant · ×0 files · ×0 uses

```ts
export const isCheckedOut
```

<a id="interface-landingOf"></a>

**`landingOf`** · `packages/agent-factory/src/central-worktree/central-test-kit.ts:187-199` · function · ×0 files · ×0 uses

```ts
export async function landingOf(central: CentralBranch): Promise<CentralLanding>
```

What a kind would supply to land `central` as `feat: landed`, under the factory.yaml of its target.

<a id="interface-makeCentral"></a>

**`makeCentral`** · `packages/agent-factory/src/central-worktree/central-test-kit.ts:35-45` · function · ×0 files · ×0 uses

```ts
export async function makeCentral(kind: CentralKind, repo: string, target = "main"): Promise<CentralBranch>
```

A new central branch at the tip of `target`, a branch of `repo` with a `factory.yaml`; its record is open.

<a id="interface-makeCentralWithWork"></a>

**`makeCentralWithWork`** · `packages/agent-factory/src/central-worktree/central-test-kit.ts:165-167` · function · ×0 files · ×0 uses

```ts
export async function makeCentralWithWork(kind: CentralKind, repo: string, target = "main"): Promise<CentralBranch>
```

A central branch forked from `target` with two commits: `b.txt` and `c.txt`.

<a id="interface-makeTaskCheckout"></a>

**`makeTaskCheckout`** · `packages/agent-factory/src/central-worktree/central-test-kit.ts:149-157` · function · ×0 files · ×0 uses

```ts
export function makeTaskCheckout(): { repo: string; worktree: string }
```

A repo on `main` holding `README.md` and `other.txt`, and a worktree on `CHECKOUT_TASK`'s branch off it.

<a id="interface-makeWaveOfPlan"></a>

**`makeWaveOfPlan`** · `packages/agent-factory/src/central-worktree/central-test-kit.ts:59` · constant · ×0 files · ×0 uses

```ts
export const makeWaveOfPlan
```

A new wave of `plan` on its branch. A sync run finds a plan only through the waves that name it.

<a id="interface-makeWaveOfPlanWithWork"></a>

**`makeWaveOfPlanWithWork`** · `packages/agent-factory/src/central-worktree/central-test-kit.ts:170` · constant · ×0 files · ×0 uses

```ts
export const makeWaveOfPlanWithWork
```

A wave of the new plan `plan` with the two commits of `makeCentralWithWork`.

<a id="interface-recordAsWaveMerge"></a>

**`recordAsWaveMerge`** · `packages/agent-factory/src/central-worktree/central-test-kit.ts:135-142` · function · ×0 files · ×0 uses

```ts
export async function recordAsWaveMerge(repo: string, commitId: string): Promise<void>
```

Records that a wave's merge produced `commitId`: a target's gate is green on it without a proof.

<a id="interface-recordProof"></a>

**`recordProof`** · `packages/agent-factory/src/central-worktree/central-test-kit.ts:120-130` · function · ×0 files · ×0 uses

```ts
export async function recordProof(repo: string, commitId: string, end: RecordedProofEnd): Promise<string>
```

Records a proof of `commitId` that ended as `end`, without running one; its id.

<a id="interface-recordedFork"></a>

**`recordedFork`** · `packages/agent-factory/src/central-worktree/central-test-kit.ts:100` · constant · ×0 files · ×0 uses

```ts
export const recordedFork
```

Makes `fork` with a record step that succeeds; answers the branch the step was given.
