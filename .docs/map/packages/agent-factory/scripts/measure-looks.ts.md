# `packages/agent-factory/scripts/measure-looks.ts`

Benchmark of what a supervising session costs with a factory of real size, or with one running task when idle.

It builds a synthetic store in a temporary home and runs the notifier, or a waiting call, of a chosen factory release on it without starting agents.

Consumes:
- The modules of the factory root it measures, older releases included
- A stand-in for the engine that speaks harness-bridge's wire (idle mode)

Provides:
- `bun scripts/measure-looks.ts [root] [seconds] [widget|no-widget|idle]`, printing looks, CPU and reads

Invariants:
- It may import only what the oldest measured release also exports
- The environment is emptied and nothing is written unless the measured factory home lies in the temporary home

Facts:
- Task records and their `<id>.start` command files are written by hand, as are the session files; no format migration of the measured root is run
- It passes the notifier an option of older releases' notifiers that the current one no longer has, so that an older root can be measured
- An idle process carries the tasks' session ids as arguments, so that they count as running

## Directory

- [`packages/agent-factory/scripts/`](../scripts.md)

## Imports

- [`packages/agent-factory/src/actions/notifier.ts`](../src/actions/notifier.ts.md)
- [`packages/agent-factory/src/base/home.ts`](../src/base/home.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](../src/base/lock.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../src/task/launch.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](../src/task/tasks.ts.md)
- [`packages/agent-factory/src/wave/wave-kept.ts`](../src/wave/wave-kept.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../src/wave/wave-store.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](../src/wave/wave-views.ts.md)
- [`packages/harness-bridge/src/pi/wire/operations.ts`](../../harness-bridge/src/pi/wire/operations.ts.md)
- [`packages/harness-bridge/src/pi/wire/paths.ts`](../../harness-bridge/src/pi/wire/paths.ts.md)
- [`packages/harness-bridge/src/pi/wire/protocol.ts`](../../harness-bridge/src/pi/wire/protocol.ts.md)
- [`packages/harness-bridge/src/values.ts`](../../harness-bridge/src/values.ts.md)
