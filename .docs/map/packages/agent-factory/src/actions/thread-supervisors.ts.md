# `packages/agent-factory/src/actions/thread-supervisors.ts`

Delivers factory notices to engine threads from outside their Pi process, as context added to the thread

A supervisor in Pi watches for notices itself; a thread supervisor bound to the tool server has no extension to do so, and an engine session whose Pi process was closed has none any more. The tool server process therefore runs a notifier for each of them and hands the thread its news, starting a turn only when the news needs one.

Consumes:
- The directory of supervisor binding files and that of delivery records, both owned by the tool server
- From its caller: how to wake a supervisor session, the engine to look up and inject into a session, and where errors go
- The notifier's decision whether a notice starts a turn

Provides:
- One delivery per look that claimed notices: their briefs whole for the agent, one line of limited length for the transcript; notices of made retries get a delivery of their own
- A delivery that asks for a turn only when the notifier starts one with any of its notices
- A refused supervisor wake, or an injection refused as `conflict`, reported and followed by a delivery with the same notices at a later look
- Delivery to engine sessions only while their own process is gone, no binding exists and the engine knows the session
- Delivery of plan messages to a closed session without other open work: it gets a delivery record while a message is due to it

Invariants:
- A session's notifier starts once its file appears and can be read, and stops once the file is gone; a file rewritten in place keeps it
- Starts and stops run one after another, so a removal during a start is applied by the next pass
- Claims of an engine injection are given back only after a `conflict`, where the engine added nothing: after any other failure it may have, and a repeat would tell twice
- A delivery record is dropped once nothing of the session is open or the engine does not know the session

State:
- In memory: one notifier per served session, and the briefs of the look being sent

Facts:
- A look sends its notices synchronously, which is why collecting them until the next microtask yields one delivery; an asynchronous send would split it
- Every notice of a look gets the same promise, so all of them fail or succeed together
- The transcript line must stay within the tool server's limit for wake lines, or the wake is refused
- A wake already begun when the binding goes is not called back
- A session whose file went stays listed until its notifier has stopped, so stopping the whole delivery meanwhile waits for it too
- Engine session delivery watches no repository, so origin-less plan waves stay with the supervisors open there
- The check for due plan messages runs 5 s after the start or the last change of the message folder, so that an open session's own notifier takes the message first, and every 60 s; it only writes records, the session's notifier delivers
- A repository whose plan messages cannot be read is reported as an error at each check; the due messages of the other repositories still get their records
- A session the engine does not know loses its record at once and gets it again at the next check while its message stays due

## Directory

- [`packages/agent-factory/src/actions/`](../actions.md)

## Imports

- [`packages/agent-factory/src/actions/notifier.ts`](notifier.ts.md)
- [`packages/agent-factory/src/agents/tool-server.ts`](../agents/tool-server.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](../base/lock.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/notify/notified.ts`](../notify/notified.ts.md)
- [`packages/agent-factory/src/notify/plan-messages.ts`](../notify/plan-messages.ts.md)

## Imported by

- [`packages/agent-factory/src/agents/tool-server-runner.ts`](../agents/tool-server-runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`startEngineSessionDelivery`](#interface-startEngineSessionDelivery) | function | ×1 | ×1 |  | `packages/agent-factory/src/actions/thread-supervisors.ts:188-240` |
| [`startThreadSupervisors`](#interface-startThreadSupervisors) | function | ×1 | ×1 |  | `packages/agent-factory/src/actions/thread-supervisors.ts:144-152` |
| [`EngineSessionDeliveryOptions`](#interface-EngineSessionDeliveryOptions) | interface | ×0 | ×0 |  | `packages/agent-factory/src/actions/thread-supervisors.ts:46-51` |
| [`ThreadSupervisorsOptions`](#interface-ThreadSupervisorsOptions) | interface | ×0 | ×0 |  | `packages/agent-factory/src/actions/thread-supervisors.ts:41-44` |

<a id="interface-startEngineSessionDelivery"></a>

**`startEngineSessionDelivery`** · `packages/agent-factory/src/actions/thread-supervisors.ts:188-240` · function · ×1 files · ×1 uses

```ts
export function startEngineSessionDelivery({ engine, onError, dueMessageGraceMs = DUE_MESSAGE_GRACE_MS }: EngineSessionDeliveryOptions): { stop(): Promise<void> }
```

<a id="interface-startThreadSupervisors"></a>

**`startThreadSupervisors`** · `packages/agent-factory/src/actions/thread-supervisors.ts:144-152` · function · ×1 files · ×1 uses

```ts
export function startThreadSupervisors({ wake, onError }: ThreadSupervisorsOptions): { stop(): Promise<void> }
```

<a id="interface-EngineSessionDeliveryOptions"></a>

**`EngineSessionDeliveryOptions`** · `packages/agent-factory/src/actions/thread-supervisors.ts:46-51` · interface · ×0 files · ×0 uses

```ts
export interface EngineSessionDeliveryOptions
```

<a id="interface-ThreadSupervisorsOptions"></a>

**`ThreadSupervisorsOptions`** · `packages/agent-factory/src/actions/thread-supervisors.ts:41-44` · interface · ×0 files · ×0 uses

```ts
export interface ThreadSupervisorsOptions
```
