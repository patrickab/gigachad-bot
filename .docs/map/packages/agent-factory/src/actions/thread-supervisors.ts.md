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

## Directory

- [`packages/agent-factory/src/actions/`](../actions.md)

## Imports

- [`packages/agent-factory/src/actions/notifier.ts`](notifier.ts.md)
- [`packages/agent-factory/src/agents/tool-server.ts`](../agents/tool-server.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](../base/lock.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)

## Imported by

- [`packages/agent-factory/src/agents/tool-server-runner.ts`](../agents/tool-server-runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`startEngineSessionDelivery`](#interface-startEngineSessionDelivery) | function | ×1 | ×1 |  | `packages/agent-factory/src/actions/thread-supervisors.ts:143-189` |
| [`startThreadSupervisors`](#interface-startThreadSupervisors) | function | ×1 | ×1 |  | `packages/agent-factory/src/actions/thread-supervisors.ts:133-141` |
| [`EngineSessionDeliveryOptions`](#interface-EngineSessionDeliveryOptions) | interface | ×0 | ×0 |  | `packages/agent-factory/src/actions/thread-supervisors.ts:37-40` |
| [`ThreadSupervisorsOptions`](#interface-ThreadSupervisorsOptions) | interface | ×0 | ×0 |  | `packages/agent-factory/src/actions/thread-supervisors.ts:32-35` |

<a id="interface-startEngineSessionDelivery"></a>

**`startEngineSessionDelivery`** · `packages/agent-factory/src/actions/thread-supervisors.ts:143-189` · function · ×1 files · ×1 uses

```ts
export function startEngineSessionDelivery({ engine, onError }: EngineSessionDeliveryOptions): { stop(): Promise<void> }
```

<a id="interface-startThreadSupervisors"></a>

**`startThreadSupervisors`** · `packages/agent-factory/src/actions/thread-supervisors.ts:133-141` · function · ×1 files · ×1 uses

```ts
export function startThreadSupervisors({ wake, onError }: ThreadSupervisorsOptions): { stop(): Promise<void> }
```

<a id="interface-EngineSessionDeliveryOptions"></a>

**`EngineSessionDeliveryOptions`** · `packages/agent-factory/src/actions/thread-supervisors.ts:37-40` · interface · ×0 files · ×0 uses

```ts
export interface EngineSessionDeliveryOptions
```

<a id="interface-ThreadSupervisorsOptions"></a>

**`ThreadSupervisorsOptions`** · `packages/agent-factory/src/actions/thread-supervisors.ts:32-35` · interface · ×0 files · ×0 uses

```ts
export interface ThreadSupervisorsOptions
```
