# `packages/harness-bridge/src/pi/service/injectedContext.ts`

Puts information from outside, such as a finished background process, into a running or idle session.

The agent then sees the information as context instead of as a user message. An injection goes into the running turn, starts a turn of its own when it asks for a reaction, or is quietly added to an idle conversation. Most of the module makes sure that an injection racing the end or the interrupt of a turn is neither lost nor given twice.

Consumes:
- The engine extension's inject command inside Pi, which stores the injection as a custom message
- Pi's run start and message end events, which show when a steered injection can be sent and when it was read
- Turn control's mark on a turn being interrupted, and its signal right before an interrupt empties Pi's queue

Provides:
- Delivery of a validated injection, answering whether it went into a running turn, started one or was added idle
- A second delivery of what a run left unread when its turn ended
- Word to turn control that Pi holds an unread injection, during which the user's steers stay held

Invariants:
- An injection is steered only after Pi's run of that turn began; earlier it would land before the turn's user message
- Nothing is steered into a turn once its interrupt was requested
- A steered injection counts as unread until Pi's message end carries the same details
- An injection an interrupt overtook is kept in the conversation and never starts a turn, whatever it asked for
- A redelivered injection keeps its stored details, so its transcript item keeps its turn

State:
- Unread injections, begun runs and waiters per session, in memory; a service restart forgets unread injections

Facts:
- Pi can be idle again before the service took its settled event; the inject command then starts a new run inside the stopped turn
- The running turn is read on arrival, before any await: the reads before delivery can outlast a whole interrupt
- Injections with equal details are interchangeable when matching what Pi read
- After a turn that ended without an interrupt, Pi's queue may still hold an unread injection: a turn already running again reads it, else the queue is emptied before redelivery
- A redelivery that fails is only logged to stderr, so that injection and those of the same turn still to be redelivered after it are lost
- An idle append is refused while a Pi outside the service holds the session, as a turn start is
- The summary must be one line; empty text or summary is rejected

## Directory

- [`packages/harness-bridge/src/pi/service/`](../service.md)

## Imports

- [`packages/harness-bridge/src/pi/ids.ts`](../ids.ts.md)
- [`packages/harness-bridge/src/pi/piExtension.ts`](../piExtension.ts.md)
- [`packages/harness-bridge/src/pi/piProcess.ts`](../piProcess.ts.md)
- [`packages/harness-bridge/src/pi/service/liveSession.ts`](liveSession.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)
- [`packages/harness-bridge/src/pi/service/sessions.ts`](sessions.ts.md)
- [`packages/harness-bridge/src/pi/service/turnControl.ts`](turnControl.ts.md)
- [`packages/harness-bridge/src/pi/transcriptItems.ts`](../transcriptItems.ts.md)
- [`packages/harness-bridge/src/values.ts`](../../values.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/engine.ts`](../engine.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`INJECTED_CONTEXT_METHODS`](#interface-INJECTED_CONTEXT_METHODS) | constant | ×1 | ×1 | The service method of the `Engine` operation of the same name; input `{ id, ...InjectedContext }`. | `packages/harness-bridge/src/pi/service/injectedContext.ts:45-47` |
| [`default`](#interface-default) | unknown | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/injectedContext.ts:74` |

<a id="interface-INJECTED_CONTEXT_METHODS"></a>

**`INJECTED_CONTEXT_METHODS`** · `packages/harness-bridge/src/pi/service/injectedContext.ts:45-47` · constant · ×1 files · ×1 uses

```ts
export const INJECTED_CONTEXT_METHODS
```

The service method of the `Engine` operation of the same name; input `{ id, ...InjectedContext }`.

<a id="interface-default"></a>

**`default`** · `packages/harness-bridge/src/pi/service/injectedContext.ts:74` · unknown · ×1 files · ×1 uses
