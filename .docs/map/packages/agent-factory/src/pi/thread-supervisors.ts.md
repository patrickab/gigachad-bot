# `packages/agent-factory/src/pi/thread-supervisors.ts`

Delivers factory notices to supervisors that run as engine threads, as context added to the thread

A supervisor in Pi watches for notices itself; one that runs as a thread of another engine has no extension to do so. The tool server process therefore runs a notifier for each bound thread supervisor and hands the thread its news, starting a turn only when the news needs one.

Consumes:
- The directory of supervisor binding files, one per bound session, owned by the tool server
- From its caller: how to wake a session, as a promise that rejects when the wake was refused, and where errors go
- The notifier's decision whether a notice starts a turn

Provides:
- One wake per look that claimed notices: their briefs whole for the agent, one line of limited length for the transcript; notices of made retries get a wake of their own
- A wake that asks for a turn only when the notifier starts one with any of its notices
- A refused wake reported once and followed by a wake with the same notices at a later look

Invariants:
- A session's notifier starts once its binding file appears and can be read, and stops once the file is gone; a file rewritten in place keeps it
- Starts and stops run one after another, so a removal during a start is applied by the next pass

State:
- In memory: one notifier per bound session, and the briefs of the look being sent

Facts:
- A look sends its notices synchronously, which is why collecting them until the next microtask yields one wake; an asynchronous send would split it
- Every notice of a look gets the same wake promise, so all of them fail or succeed together
- The transcript line must stay within the tool server's limit for wake lines, or the wake is refused
- A wake already begun when the binding goes is not called back
- A session whose binding went stays listed until its notifier has stopped, so stopping the whole delivery meanwhile waits for it too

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
| [`startThreadSupervisors`](#interface-startThreadSupervisors) | function | ×1 | ×1 | `stop` resolves when every notifier's `stop` has: their running looks deliver or give back what they claimed, in… | `packages/agent-factory/src/pi/thread-supervisors.ts:68-118` |
| [`ThreadSupervisorsOptions`](#interface-ThreadSupervisorsOptions) | interface | ×0 | ×0 |  | `packages/agent-factory/src/pi/thread-supervisors.ts:26-29` |

<a id="interface-startThreadSupervisors"></a>

**`startThreadSupervisors`** · `packages/agent-factory/src/pi/thread-supervisors.ts:68-118` · function · ×1 files · ×1 uses

```ts
export function startThreadSupervisors(options: ThreadSupervisorsOptions): { stop(): Promise<void> }
```

`stop` resolves when every notifier's `stop` has: their running looks deliver or give back what they claimed, in bounded time.

<a id="interface-ThreadSupervisorsOptions"></a>

**`ThreadSupervisorsOptions`** · `packages/agent-factory/src/pi/thread-supervisors.ts:26-29` · interface · ×0 files · ×0 uses

```ts
export interface ThreadSupervisorsOptions
```
