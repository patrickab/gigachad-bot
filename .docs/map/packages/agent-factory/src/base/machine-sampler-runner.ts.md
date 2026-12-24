# `packages/agent-factory/src/base/machine-sampler-runner.ts`

Background process that records the machine's load at a fixed interval while the factory works
Entry: Process of the machine sampler, started with bun by the factory itself

It is started beside the factory's other background processes and ends by itself when nothing of the factory has run for a while. Its samples let the statistics show how busy the machine was.

Consumes:
- What to watch and how often, as JSON in its first argument
- The sampler's lock, handed over by the process that started it

Provides:
- One `machine_sample` fact per interval

Invariants:
- Samples only while the lock names this process, so one sampler records per factory home
- Starts no process of its own

State:
- In memory: the previous reading and when the factory last worked

Facts:
- It waits up to 5 s for the lock; when its starter died before the handover it takes the stale lock itself
- It exits with 0 also when it never got the lock

## Directory

- [`packages/agent-factory/src/base/`](../base.md)

## Imports

- [`packages/agent-factory/src/base/lock.ts`](lock.ts.md)
- [`packages/agent-factory/src/base/machine-sampler.ts`](machine-sampler.ts.md)
- [`packages/agent-factory/src/base/run-facts.ts`](run-facts.ts.md)
