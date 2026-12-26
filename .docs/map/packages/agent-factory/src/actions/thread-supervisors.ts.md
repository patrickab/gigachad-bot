# `packages/agent-factory/src/actions/thread-supervisors.ts`

Delivers factory notices to engine threads from outside their Pi process, as context added to the thread

A supervisor in Pi watches for notices itself; a thread supervisor bound to the tool server has no extension to do so, and an engine session whose Pi process was closed has none any more. The tool server process therefore runs a notifier for each of them and hands the thread its news, starting a turn only when the news needs one.

Consumes:
- The directory of supervisor binding files and that of delivery records, both owned by the tool server
- From its caller: how to wake a supervisor session, the engine to look up and inject into a session, and where errors go
- The notifier's decision whether a notice starts a turn
- The pool messages waiting for posts, and which session supervises a post, both asked through `notify/supervisor-inbox.ts`
- The handover of waiting pool messages to a live wave runner of an older release (`wave/older-messages.ts`), which says whether it handed any over
- The takeover of messages an older release stored by plan name (`notify/older-plan-messages.ts`)

Provides:
- One delivery per look that claimed notices: their briefs whole for the agent, one line of limited length for the transcript; notices of made retries get a delivery of their own
- A delivery that asks for a turn only when the notifier starts one with any of its notices
- A refused supervisor wake, or an injection refused as `conflict`, reported and followed by a delivery with the same notices at a later look
- Delivery to engine sessions only while their own process is gone, no binding exists and the engine knows the session
- A pool message is a wake of its own that starts a turn, keyed by the message, in the order they came; one that failed holds back the later ones of its look
- A closed session gets a delivery record while a pool message waits for it, so that an engine session without a process is woken; not while a live process delivers any message to that session
- A poke of the wave of an orchestrator for whom a waking message waits; a plain message pokes nothing, unless it was handed over to a live runner of an older release
- The repetition of the takeover of an older release's messages: at the start of each look at waiting messages
- A coder's waiting message signals its live runner or starts one for a task at rest that it takes up (`wave/coder-delivery.ts`), on arrival and at each look

Invariants:
- A session's notifier starts once its file appears and can be read, and stops once the file is gone; a file rewritten in place keeps it
- Starts and stops run one after another, so a removal during a start is applied by the next pass
- Claims of notices are given back only after a `conflict`, where the engine added nothing; a pool message is given back after any failure, as its key keeps the engine from adding it twice
- A delivery record is dropped once nothing of the session is open or the engine does not know the session
- The handover comes before the poke, both when a message arrives and at each look, so that an older runner finds the message in its log
- The takeover runs before the waiting posts are read, so the same look serves what it posted; its failure is reported and does not keep the look from running

State:
- In memory: one notifier per served session, and the briefs of the look being sent

Facts:
- A look sends its notices synchronously, which is why collecting them until the next microtask yields one delivery; an asynchronous send would split it
- Every notice of a look gets the same promise, so all of them fail or succeed together; pool messages each have their own
- The transcript line must stay within the tool server's limit for wake lines, or the wake is refused
- A wake already begun when the binding goes is not called back
- A session whose file went stays listed until its notifier has stopped, so stopping the whole delivery meanwhile waits for it too
- Engine session delivery watches no repository, so origin-less plan waves stay with the supervisors open there
- The look at waiting messages runs 5 s after the start, the last arrived message or the 60 s tick, so that an open session's own notifier takes the message first; it delivers nothing to a session itself
- A post whose supervisor cannot be found out is reported as an error at each look; the other posts are still served
- A session the engine does not know loses its record at once and gets it again at the next check while its message stays due
- A returned message counts as a question here, so it pokes the wave at each look until the runner fetched it: one turn too many is cheaper than a wave that rests for good

## Directory

- [`packages/agent-factory/src/actions/`](../actions.md)

## Imports

- [`packages/agent-factory/src/actions/notifier.ts`](notifier.ts.md)
- [`packages/agent-factory/src/agents/message-client.ts`](../agents/message-client.ts.md)
- [`packages/agent-factory/src/agents/messages.ts`](../agents/messages.ts.md)
- [`packages/agent-factory/src/agents/tool-server.ts`](../agents/tool-server.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](../base/lock.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/notify/older-plan-messages.ts`](../notify/older-plan-messages.ts.md)
- [`packages/agent-factory/src/notify/supervisor-inbox.ts`](../notify/supervisor-inbox.ts.md)
- [`packages/agent-factory/src/wave/coder-delivery.ts`](../wave/coder-delivery.ts.md)
- [`packages/agent-factory/src/wave/older-messages.ts`](../wave/older-messages.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)

## Imported by

- [`packages/agent-factory/src/agents/tool-server-runner.ts`](../agents/tool-server-runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`KeyedWake`](#interface-KeyedWake) | type | ×1 | ×1 | `key`: given for a pool message only. A repeated wake with the key of an earlier one adds nothing to the session. | `packages/agent-factory/src/actions/thread-supervisors.ts:59` |
| [`MessageReactions`](#interface-MessageReactions) | interface | ×1 | ×1 |  | `packages/agent-factory/src/actions/thread-supervisors.ts:77-81` |
| [`startEngineSessionDelivery`](#interface-startEngineSessionDelivery) | function | ×1 | ×1 |  | `packages/agent-factory/src/actions/thread-supervisors.ts:257-297` |
| [`startMessageReactions`](#interface-startMessageReactions) | function | ×1 | ×1 | `stop` waits for a running look. | `packages/agent-factory/src/actions/thread-supervisors.ts:199-255` |
| [`startThreadSupervisors`](#interface-startThreadSupervisors) | function | ×1 | ×1 |  | `packages/agent-factory/src/actions/thread-supervisors.ts:185-193` |
| [`wakeOrigin`](#interface-wakeOrigin) | constant | ×1 | ×1 | What the tool server's process adds to a wake it gives the engine itself. | `packages/agent-factory/src/actions/thread-supervisors.ts:84` |
| [`EngineSessionDeliveryOptions`](#interface-EngineSessionDeliveryOptions) | interface | ×0 | ×0 |  | `packages/agent-factory/src/actions/thread-supervisors.ts:66-69` |
| [`MessageReactionsOptions`](#interface-MessageReactionsOptions) | interface | ×0 | ×0 |  | `packages/agent-factory/src/actions/thread-supervisors.ts:71-75` |
| [`ThreadSupervisorsOptions`](#interface-ThreadSupervisorsOptions) | interface | ×0 | ×0 |  | `packages/agent-factory/src/actions/thread-supervisors.ts:61-64` |

<a id="interface-KeyedWake"></a>

**`KeyedWake`** · `packages/agent-factory/src/actions/thread-supervisors.ts:59` · type · ×1 files · ×1 uses

```ts
export type KeyedWake
```

`key`: given for a pool message only. A repeated wake with the key of an earlier one adds nothing to the session.

<a id="interface-MessageReactions"></a>

**`MessageReactions`** · `packages/agent-factory/src/actions/thread-supervisors.ts:77-81` · interface · ×1 files · ×1 uses

```ts
export interface MessageReactions
```

<a id="interface-startEngineSessionDelivery"></a>

**`startEngineSessionDelivery`** · `packages/agent-factory/src/actions/thread-supervisors.ts:257-297` · function · ×1 files · ×1 uses

```ts
export function startEngineSessionDelivery({ engine, onError }: EngineSessionDeliveryOptions): { stop(): Promise<void> }
```

<a id="interface-startMessageReactions"></a>

**`startMessageReactions`** · `packages/agent-factory/src/actions/thread-supervisors.ts:199-255` · function · ×1 files · ×1 uses

```ts
export function startMessageReactions({ onError, graceMs = MESSAGE_GRACE_MS }: MessageReactionsOptions): MessageReactions
```

`stop` waits for a running look.

<a id="interface-startThreadSupervisors"></a>

**`startThreadSupervisors`** · `packages/agent-factory/src/actions/thread-supervisors.ts:185-193` · function · ×1 files · ×1 uses

```ts
export function startThreadSupervisors({ wake, onError }: ThreadSupervisorsOptions): { stop(): Promise<void> }
```

<a id="interface-wakeOrigin"></a>

**`wakeOrigin`** · `packages/agent-factory/src/actions/thread-supervisors.ts:84` · constant · ×1 files · ×1 uses

```ts
export const wakeOrigin
```

What the tool server's process adds to a wake it gives the engine itself.

<a id="interface-EngineSessionDeliveryOptions"></a>

**`EngineSessionDeliveryOptions`** · `packages/agent-factory/src/actions/thread-supervisors.ts:66-69` · interface · ×0 files · ×0 uses

```ts
export interface EngineSessionDeliveryOptions
```

<a id="interface-MessageReactionsOptions"></a>

**`MessageReactionsOptions`** · `packages/agent-factory/src/actions/thread-supervisors.ts:71-75` · interface · ×0 files · ×0 uses

```ts
export interface MessageReactionsOptions
```

<a id="interface-ThreadSupervisorsOptions"></a>

**`ThreadSupervisorsOptions`** · `packages/agent-factory/src/actions/thread-supervisors.ts:61-64` · interface · ×0 files · ×0 uses

```ts
export interface ThreadSupervisorsOptions
```
