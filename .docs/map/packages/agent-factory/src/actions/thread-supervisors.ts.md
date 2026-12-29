# `packages/agent-factory/src/actions/thread-supervisors.ts`

Delivers factory notices and waiting agent messages to engine threads from outside their Pi process

A supervisor in Pi watches for notices itself; a thread supervisor bound to the tool server has no extension to do so, and an engine session whose Pi process was closed has none any more. The tool server process therefore runs a notifier for each of them, and reacts to messages that wait for a supervisor, orchestrator or coder.

Consumes:
- The directories of supervisor binding files and of delivery records, both owned by the tool server
- From its caller: how to wake a supervisor session, the engine to look up and inject into a session, and where errors go
- The notifier, and its decision whether a notice starts a turn
- The pool messages waiting for posts and which session supervises a post (`notify/supervisor-inbox.ts`)

Provides:
- The notices of one look as one wake: their briefs whole for the agent, one line of at most 500 characters for the transcript, starting a turn when one of them does
- A wake of its own for each pool message, keyed by the message, in order; one that failed holds back the later ones of its look
- Delivery to engine sessions only while their own process is gone, no binding exists and the engine knows the session
- A delivery record for a session whose pool message waits, unless a live process is delivering to it
- A poke of an orchestrating or building wave when its orchestrator's message arrives, or waits other than as a late return
- On arrival and at each look, delivery to a coder: its runner is signalled, or a task at rest gets one (`wave/coder-delivery.ts`)

Invariants:
- One notifier per session file: started when the file appears, stopped when it goes, kept when it is rewritten in place
- Starts and stops run one after another, so a removal during a start is applied by the next pass
- In engine session delivery a failed injection gives claims back only after a `conflict`, where nothing was added, or for a keyed pool message, which the engine adds once; other failures are only reported
- A delivery record is dropped once nothing of the session is open or the engine does not know the session

State:
- In memory: one notifier per served session, and the briefs of the look being sent

Facts:
- A look sends its notices synchronously, which is why collecting them until the next microtask yields one wake; an asynchronous send would split it
- All notices of a look get the same promise, so they fail or succeed together
- A supervisor workspace outside a git repository silently gets no repository; another lookup failure is reported, and plans' waves without a declaring session then give it no notice
- Engine session delivery watches no repository, so plan waves without an origin stay with the supervisors open there
- The look at waiting messages runs 5 s after the start, the last arrived message or the 60 s tick, so an open session takes a message first; arrivals are only a hint
- A post that fails to be served is reported at each look; the others are still served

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
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/notify/supervisor-inbox.ts`](../notify/supervisor-inbox.ts.md)
- [`packages/agent-factory/src/wave/coder-delivery.ts`](../wave/coder-delivery.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)

## Imported by

- [`packages/agent-factory/src/agents/tool-server-runner.ts`](../agents/tool-server-runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MessageReactions`](#interface-MessageReactions) | interface | ×1 | ×1 |  | `packages/agent-factory/src/actions/thread-supervisors.ts:72-76` |
| [`startEngineSessionDelivery`](#interface-startEngineSessionDelivery) | function | ×1 | ×1 |  | `packages/agent-factory/src/actions/thread-supervisors.ts:258-297` |
| [`startMessageReactions`](#interface-startMessageReactions) | function | ×1 | ×1 | `stop` waits for a running look. | `packages/agent-factory/src/actions/thread-supervisors.ts:204-256` |
| [`startThreadSupervisors`](#interface-startThreadSupervisors) | function | ×1 | ×1 |  | `packages/agent-factory/src/actions/thread-supervisors.ts:186-194` |
| [`EngineSessionDeliveryOptions`](#interface-EngineSessionDeliveryOptions) | interface | ×0 | ×0 |  | `packages/agent-factory/src/actions/thread-supervisors.ts:61-64` |
| [`MessageReactionsOptions`](#interface-MessageReactionsOptions) | interface | ×0 | ×0 |  | `packages/agent-factory/src/actions/thread-supervisors.ts:66-70` |
| [`ThreadSupervisorsOptions`](#interface-ThreadSupervisorsOptions) | interface | ×0 | ×0 |  | `packages/agent-factory/src/actions/thread-supervisors.ts:55-59` |

<a id="interface-MessageReactions"></a>

**`MessageReactions`** · `packages/agent-factory/src/actions/thread-supervisors.ts:72-76` · interface · ×1 files · ×1 uses

```ts
export interface MessageReactions
```

<a id="interface-startEngineSessionDelivery"></a>

**`startEngineSessionDelivery`** · `packages/agent-factory/src/actions/thread-supervisors.ts:258-297` · function · ×1 files · ×1 uses

```ts
export function startEngineSessionDelivery({ engine, onError }: EngineSessionDeliveryOptions): { stop(): Promise<void> }
```

<a id="interface-startMessageReactions"></a>

**`startMessageReactions`** · `packages/agent-factory/src/actions/thread-supervisors.ts:204-256` · function · ×1 files · ×1 uses

```ts
export function startMessageReactions({ onError, graceMs = MESSAGE_GRACE_MS }: MessageReactionsOptions): MessageReactions
```

`stop` waits for a running look.

<a id="interface-startThreadSupervisors"></a>

**`startThreadSupervisors`** · `packages/agent-factory/src/actions/thread-supervisors.ts:186-194` · function · ×1 files · ×1 uses

```ts
export function startThreadSupervisors({ wake, onError }: ThreadSupervisorsOptions): { stop(): Promise<void> }
```

<a id="interface-EngineSessionDeliveryOptions"></a>

**`EngineSessionDeliveryOptions`** · `packages/agent-factory/src/actions/thread-supervisors.ts:61-64` · interface · ×0 files · ×0 uses

```ts
export interface EngineSessionDeliveryOptions
```

<a id="interface-MessageReactionsOptions"></a>

**`MessageReactionsOptions`** · `packages/agent-factory/src/actions/thread-supervisors.ts:66-70` · interface · ×0 files · ×0 uses

```ts
export interface MessageReactionsOptions
```

<a id="interface-ThreadSupervisorsOptions"></a>

**`ThreadSupervisorsOptions`** · `packages/agent-factory/src/actions/thread-supervisors.ts:55-59` · interface · ×0 files · ×0 uses

```ts
export interface ThreadSupervisorsOptions
```
