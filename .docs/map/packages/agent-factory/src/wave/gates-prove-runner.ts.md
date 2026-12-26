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
- The wake-up logic is private to the module and runs only when the file is the process's entry

## Directory

- [`packages/agent-factory/src/wave/`](../wave.md)

## Imports

- [`packages/agent-factory/src/base/job.ts`](../base/job.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/central/central.ts`](../central/central.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](wave-store.ts.md)
