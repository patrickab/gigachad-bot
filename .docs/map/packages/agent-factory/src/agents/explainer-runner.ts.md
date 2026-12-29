# `packages/agent-factory/src/agents/explainer-runner.ts`

Detached background job that works through one repository's queue of explainer requests until none is left.
Entry: Explainer job process: `bun explainer-runner.ts <explainer dir>`, started by the explainer's wake

It is started as `bun explainer-runner.ts <explainer dir>` with that job's lock already held, and hands each queued item to a scout agent.

Consumes:
- The explainer directory given as its argument, from which the repository checkout is read
- The explainer queue, the scout that does the work and the shared job wrapper with its lock

Provides:
- One run over the repository's explainer queue

Invariants:
- After a successful run it gives up its lock and wakes the explainers once more: a wake that came while it held the lock started nothing
- After an error it does not wake again, else a lasting fault would start jobs without end; the next wake tries again

## Directory

- [`packages/agent-factory/src/agents/`](../agents.md)

## Imports

- [`packages/agent-factory/src/agents/explainer-queue.ts`](explainer-queue.ts.md)
- [`packages/agent-factory/src/agents/explainers.ts`](explainers.ts.md)
- [`packages/agent-factory/src/base/job.ts`](../base/job.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](../base/lock.ts.md)
