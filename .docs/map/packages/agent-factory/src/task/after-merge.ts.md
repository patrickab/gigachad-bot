# `packages/agent-factory/src/task/after-merge.ts`

Runs a repository's after-merge hooks, such as package installs, in the primary checkout when lockfiles changed.

A merge, an upstream sync and a resume use it. A marker file records that a run is owed until all hooks passed, so a failed or cut-off install is run again.

Consumes:
- `hooks.after_merge` of the factory config and the list of lockfile names

Provides:
- Whether changed paths call for the hooks, a run that stops at the first failing command and answers its steps and failure, and whether a run is still owed

Invariants:
- One run at a time per repository over all its commands, so another run's success cannot clear what this one still owes
- The names and shape of `factory-after-merge.pid` and `factory-after-merge.owed` stay: older releases read them

State:
- `factory-after-merge.pid` (lock) and `factory-after-merge.owed` (marker) in the git common dir

Facts:
- The lock is apart from the merge lock, so a long install holds up no move of the target
- A repository without after-merge commands gets no marker

## Directory

- [`packages/agent-factory/src/task/`](../task.md)

## Imports

- [`packages/agent-factory/src/base/config.ts`](../base/config.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](../base/lock.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/task/gates.ts`](gates.ts.md)
- [`packages/agent-factory/src/task/state.ts`](state.ts.md)

## Imported by

- [`packages/agent-factory/src/task/merge.ts`](merge.ts.md)
- [`packages/agent-factory/src/task/ops.ts`](ops.ts.md)
- [`packages/agent-factory/src/task/upstream.ts`](upstream.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`needsAfterMerge`](#interface-needsAfterMerge) | constant | ×3 | ×3 | Whether a change of `changedPaths` leaves the primary checkout's packages to `hooks.after_merge`. | `packages/agent-factory/src/task/after-merge.ts:24` |
| [`runAfterMerge`](#interface-runAfterMerge) | function | ×2 | ×2 | Runs `hooks.after_merge` in the primary checkout, which stops at the first that fails (`failure`). One run at a time… | `packages/agent-factory/src/task/after-merge.ts:31-56` |
| [`isAfterMergeOwed`](#interface-isAfterMergeOwed) | constant | ×1 | ×1 | Whether an earlier `runAfterMerge` did not finish. | `packages/agent-factory/src/task/after-merge.ts:59` |

<a id="interface-needsAfterMerge"></a>

**`needsAfterMerge`** · `packages/agent-factory/src/task/after-merge.ts:24` · constant · ×3 files · ×3 uses

```ts
export const needsAfterMerge
```

Whether a change of `changedPaths` leaves the primary checkout's packages to `hooks.after_merge`.

<a id="interface-runAfterMerge"></a>

**`runAfterMerge`** · `packages/agent-factory/src/task/after-merge.ts:31-56` · function · ×2 files · ×2 uses

```ts
export async function runAfterMerge(exec: Exec, { primary, gitDir }: { primary: string; gitDir: string }, config: FactoryConfig, status: (text: string) => void = () => undefined)
```

Runs `hooks.after_merge` in the primary checkout, which stops at the first that fails (`failure`).
One run at a time per repository, all its commands together: another run's success must not clear what this one still
owes. What fails or is cut short stays owed (`isAfterMergeOwed`).

<a id="interface-isAfterMergeOwed"></a>

**`isAfterMergeOwed`** · `packages/agent-factory/src/task/after-merge.ts:59` · constant · ×1 files · ×1 uses

```ts
export const isAfterMergeOwed
```

Whether an earlier `runAfterMerge` did not finish.
