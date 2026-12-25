# `packages/agent-factory/scripts/migrate-task-starts.ts`

One-time script that moves the start commands of old task records into files of their own.

A promotion, which makes a new release of the factory the current one, runs it once on the machine's factory home. Afterwards task listings no longer parse the start commands of the tasks it moved.

Consumes:
- Task records and their locks
- The stage of a task's wave (a group of tasks landed together)

Provides:
- Each moved task answers the same start command as before
- A line with how many records it rewrote and how many it skipped

Invariants:
- A record is read again and rewritten only under its task's lock, its start file first

Facts:
- It skips a task whose lock is held and one whose wave is open, missing or unreadable: a live wave runner of an older release may retry the task with code that knows only the inline field
- It can be run again without harm: it looks only at records that still hold the command inline

## Directory

- [`packages/agent-factory/scripts/`](../scripts.md)

## Imports

- [`packages/agent-factory/src/base/lock.ts`](../src/base/lock.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../src/base/util.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](../src/task/tasks.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../src/wave/wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../src/wave/wave-store.ts.md)
