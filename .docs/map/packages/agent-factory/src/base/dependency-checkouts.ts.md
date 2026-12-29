# `packages/agent-factory/src/base/dependency-checkouts.ts`

Gives a wave's worktrees read-only checkouts of the other repositories its plan depends on.

A plan can span repositories, so code of one wave may need another repository at an exact commit. Each such commit is checked out once per plan and linked under `.deps/` in the folders of the wave's tasks, orchestrator and reviewers, of gate proofs and of the plan's landing; a scout's folder gets no links.

Consumes:
- A wave's dependencies: repository path and commit each
- The plan's name, never its store path

Provides:
- `<dir>/.deps/<repository folder name>` holding exactly the given dependencies
- The plan and dependencies of a folder, read back from its links; each repository's path is asked of git in the linked checkout, which must still exist
- Removal of all shared checkouts of a plan

Invariants:
- Checkouts are looked for, created and removed under the plan's lock, waited for without limit: git makes the folder before its files, so a look without the lock would link an incomplete, writable checkout
- A checkout loses its write bits after creation and gets them back only for its removal
- `/.deps/` is in the repository's common `info/exclude`, so links are never committed nor seen as changes
- The checkout path holds the plan and the commit: reading links back relies on that layout

State:
- Checkouts: `<factory home>/deps/<plan>/<repository folder name>/<commit>`, detached git worktrees of the dependency
- Lock: `<factory home>/locks/deps-<plan>` with slashes replaced by dashes

Facts:
- An existing checkout folder is taken as complete: one left partial by a process killed while creating it is linked as it is
- Link and checkout paths use only the repository's folder name: two dependencies with equal folder names collide
- Stale worktree entries are pruned before a checkout is added, so a folder deleted by hand is recreated on the next link
- Linking deletes the whole `.deps` folder first, also when there are no dependencies

## Directory

- [`packages/agent-factory/src/base/`](../base.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/git.ts`](git.ts.md)
- [`packages/agent-factory/src/base/home.ts`](home.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](lock.ts.md)
- [`packages/agent-factory/src/base/run.ts`](run.ts.md)
- [`packages/agent-factory/src/base/util.ts`](util.ts.md)

## Imported by

- [`packages/agent-factory/src/central-worktree/proof.ts`](../central-worktree/proof.ts.md)
- [`packages/agent-factory/src/plan/plan-landing.ts`](../plan/plan-landing.ts.md)
- [`packages/agent-factory/src/plan/plan-stage.ts`](../plan/plan-stage.ts.md)
- [`packages/agent-factory/src/pool/borrowed-folder.ts`](../pool/borrowed-folder.ts.md)
- [`packages/agent-factory/src/pool/pi-slots-folder.ts`](../pool/pi-slots-folder.ts.md)
- [`packages/agent-factory/src/task/merge.ts`](../task/merge.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`linkDependencies`](#interface-linkDependencies) | function | ×3 | ×3 | Makes `&lt;dir>/.deps/` hold exactly a link per dependency to its shared read-only checkout of `plan` (the plan name),… | `packages/agent-factory/src/base/dependency-checkouts.ts:31-40` |
| [`linkedDependencies`](#interface-linkedDependencies) | function | ×2 | ×2 | What `linkDependencies` linked into `&lt;dir>/.deps/`, read back from the links; undefined when it holds none. | `packages/agent-factory/src/base/dependency-checkouts.ts:43-50` |
| [`removePlanCheckouts`](#interface-removePlanCheckouts) | function | ×1 | ×1 | Removes every shared checkout of `plan` (git worktree remove in its repository, then the folder). | `packages/agent-factory/src/base/dependency-checkouts.ts:53-64` |

<a id="interface-linkDependencies"></a>

**`linkDependencies`** · `packages/agent-factory/src/base/dependency-checkouts.ts:31-40` · function · ×3 files · ×3 uses

```ts
export async function linkDependencies(dir: string, plan: string, dependencies: readonly WaveDependency[]): Promise<void>
```

Makes `<dir>/.deps/` hold exactly a link per dependency to its shared read-only checkout of `plan` (the plan name), creating checkouts that are missing.

<a id="interface-linkedDependencies"></a>

**`linkedDependencies`** · `packages/agent-factory/src/base/dependency-checkouts.ts:43-50` · function · ×2 files · ×2 uses

```ts
export async function linkedDependencies(dir: string): Promise<{ plan: string; dependencies: WaveDependency[] } | undefined>
```

What `linkDependencies` linked into `<dir>/.deps/`, read back from the links; undefined when it holds none.

<a id="interface-removePlanCheckouts"></a>

**`removePlanCheckouts`** · `packages/agent-factory/src/base/dependency-checkouts.ts:53-64` · function · ×1 files · ×1 uses

```ts
export async function removePlanCheckouts(plan: string): Promise<void>
```

Removes every shared checkout of `plan` (git worktree remove in its repository, then the folder).
