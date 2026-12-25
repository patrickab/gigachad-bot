# `packages/agent-factory/src/pi/thread-supervisors.ts`

Delivers factory notices to supervisors that run as engine threads, by waking each thread with one line

A supervisor in Pi watches for notices itself; one that runs as a thread of another engine has no extension to do so. The tool server process therefore runs a notifier for each bound thread supervisor and wakes the thread when there is news.

Consumes:
- The directory of supervisor binding files, one per bound session, owned by the tool server
- From its caller: how to wake a session and where errors go

Provides:
- One wake line of limited length per look that claimed notices, with their briefs, cut off with the number of notices when too long; each retry of interrupted work gets a wake line of its own

Invariants:
- A session's notifier starts once its binding file appears and can be read, and stops once the file is gone; a file rewritten in place keeps it
- Starts and stops run one after another, so a removal during a start is applied by the next pass
- Nothing reaches a session whose binding is gone, even when a look had already claimed its notices

State:
- In memory: one notifier per bound session

Facts:
- A failed wake is not retried, though its notices are already claimed: they are not delivered again
- A look sends its notices synchronously, which is why collecting them until the next microtask yields one wake; an asynchronous send would split it

## Directory

- [`packages/agent-factory/src/pi/`](../pi.md)

## Imports

- [`packages/agent-factory/src/agents/tool-server.ts`](../agents/tool-server.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/pi/notifier.ts`](notifier.ts.md)

## Imported by

- [`packages/agent-factory/src/agents/tool-server-runner.ts`](../agents/tool-server-runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`startThreadSupervisors`](#interface-startThreadSupervisors) | function | ×1 | ×1 |  | `packages/agent-factory/src/pi/thread-supervisors.ts:44-103` |
| [`ThreadSupervisorsOptions`](#interface-ThreadSupervisorsOptions) | interface | ×0 | ×0 |  | `packages/agent-factory/src/pi/thread-supervisors.ts:22-25` |

<a id="interface-startThreadSupervisors"></a>

**`startThreadSupervisors`** · `packages/agent-factory/src/pi/thread-supervisors.ts:44-103` · function · ×1 files · ×1 uses

```ts
export function startThreadSupervisors(options: ThreadSupervisorsOptions): { stop(): void }
```

<a id="interface-ThreadSupervisorsOptions"></a>

**`ThreadSupervisorsOptions`** · `packages/agent-factory/src/pi/thread-supervisors.ts:22-25` · interface · ×0 files · ×0 uses

```ts
export interface ThreadSupervisorsOptions
```
