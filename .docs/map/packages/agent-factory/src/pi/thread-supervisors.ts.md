# `packages/agent-factory/src/pi/thread-supervisors.ts`

Delivers factory notices to engine threads that cannot receive them in a Pi process of their own

A session in Pi watches for notices itself, but a supervisor thread has no such extension, and a coding thread's Pi process is closed when it rests. The tool server process therefore watches for both kinds: it wakes a bound supervisor with one line, and gives a coding thread whose process is gone its notices through the engine.

Consumes:
- Supervisor binding files, one per bound supervisor thread
- Delivery records, one per engine session with open factory work, naming the Pi process that delivers while it runs
- From its caller: the wake of a supervisor thread, the engine, and where errors go

Provides:
- To a bound supervisor: one wake line of limited length per look that claimed notices; each retry of interrupted work gets a line of its own
- To a recorded session without a process: the briefs of one look as one injected context, which starts a turn only when a notice would start one in the session's own process

Invariants:
- A recorded session's notices are claimed only while its recorded process is gone, it has no supervisor binding and the engine knows it
- What was claimed for a recorded session is delivered even when its process came back meanwhile; nothing reaches a supervisor whose binding is gone
- Starts and stops of notifiers run one after another, so a removal during a start is applied by the next pass

State:
- In memory: one notifier per file, and claimed notices waiting for a session another program has open; a restart loses the latter

Facts:
- A failed supervisor wake is not retried although its notices are claimed
- A delivery to a recorded session is retried only after a conflict, since after any other failure the engine may have added it
- The end of a Pi process changes no file here: the next change of the factory's records or the periodic look of 60 seconds notices it
- Plan waves without an origin are not claimed for recorded sessions
- A look sends its notices synchronously, which is why collecting them until the next microtask yields one delivery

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
