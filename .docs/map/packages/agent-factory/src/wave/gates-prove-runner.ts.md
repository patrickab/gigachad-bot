# `packages/agent-factory/src/wave/gates-prove-runner.ts`

The background process that runs one gate proof, a check of a branch's tip, and wakes whoever waits for its result.

A gate proof runs a branch's blocking checks before work builds on it. After the proof ends, waves waiting for it and finished plan waves on that branch are poked so their landing can go on.

Consumes:
- The proof job and its run from the central-branch code
- The stored waves, to decide which runners to poke
- The proof id as the process's only argument

Provides:
- A wake-up of the waiting waves and of one ended wave per plan on the proven branch, whether the proof passed or failed
- On a passing proof, a poke of waves blocked by gates and a sync of what lands on the branch

Facts:
- A proof stopped by a signal answers nothing, so nobody is woken
- A failed poke is only logged
- The process runs only when the file is its entry; the test kit of in-process runners calls the same work inside the test process
- Its SIGTERM and SIGINT handlers stay until the waking ended, so a signal after the proof's end does not cut the pokes short; they are removed then, for a test process that goes on

## Directory

- [`packages/agent-factory/src/wave/`](../wave.md)

## Imports

- [`packages/agent-factory/src/base/job.ts`](../base/job.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/central-worktree/central.ts`](../central-worktree/central.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](wave-store.ts.md)

## Imported by

- [`packages/agent-factory/src/workspace/runner-test-kit.ts`](../workspace/runner-test-kit.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`proveAndWake`](#interface-proveAndWake) | function | ×1 | ×1 | Runs the proof `id` until a signal stops it, then wakes whom its end concerns; a signal that comes after the end stops… | `packages/agent-factory/src/wave/gates-prove-runner.ts:19-30` |

<a id="interface-proveAndWake"></a>

**`proveAndWake`** · `packages/agent-factory/src/wave/gates-prove-runner.ts:19-30` · function · ×1 files · ×1 uses

```ts
export async function proveAndWake(id: string): Promise<void>
```

Runs the proof `id` until a signal stops it, then wakes whom its end concerns; a signal that comes after the end stops nothing.
