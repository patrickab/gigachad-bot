# `packages/agent-factory/src/task/after-merge.ts`

`hooks.after_merge` in the primary checkout: which changed files need them, running them, whether a run is owed.…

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
