# `src/pi/service/turnControl.ts`

Pi service's turn control: send with delivery modes, interrupt, pending messages and the engine-held follow-up queue.

Steers go to Pi as a `prompt` with `streamingBehavior: steer` sent between two Pi events; follow-ups are held in the service's memory, never in Pi's follow-up queue, and start as turns of their own when the turn before ends. Interrupt drops pending messages, sends `clear_queue`, then aborts so Pi continues nothing.

Consumes:
- LiveSession.request/inEventOrder/observe/abortTurn
- Pi `prompt` (with streamingBehavior), `clear_queue`, `queue_update` events (steering list length)
- structuredOutput.ts outputRequestPrompt for the output schema
- Sessions (turns, live sessions, cancelTurnStart, onTurnEnded)

Provides:
- TURN_CONTROL_METHODS send/await/interrupt/pending
- TurnControl (dropPendingMessages, onDroppingUnreadCustomMessages) used by injectedContext.ts and lifecycle.ts

Invariants:
- A steer is pending until `queue_update.steering` no longer lists it; a `prompt` answered other than `queued` removes it at once
- clear_queue is sent before abort
- The pending list and held follow-ups live in memory only
- A turn cancelled before it reached Pi joins droppedTurns only after its RunningTurn.result resolved, so awaitTurn answers it after the session's end announcement
- A started follow-up's awaiters get the RunningTurn.result, which resolves after the session's end announcement

Facts:
- Pi's own `steer` and `follow_up` commands are not used
- The prompt response's disposition is read only here for steers

## Directory

- [`src/pi/service/`](../service.md)

## Imports

- [`src/pi/ids.ts`](../ids.ts.md)
- [`src/pi/piProcess.ts`](../piProcess.ts.md)
- [`src/pi/service/liveSession.ts`](liveSession.ts.md)
- [`src/pi/service/server.ts`](server.ts.md)
- [`src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)
- [`src/pi/service/sessions.ts`](sessions.ts.md)
- [`src/pi/structuredOutput.ts`](../structuredOutput.ts.md)

## Imported by

- [`src/pi/engine.ts`](../engine.ts.md)
- [`src/pi/service/injectedContext.ts`](injectedContext.ts.md)
- [`src/pi/service/lifecycle.ts`](lifecycle.ts.md)
- [`src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TurnControl`](#interface-TurnControl) | class | ×3 | ×4 |  | `src/pi/service/turnControl.ts:101-272` |
| [`SendInput`](#interface-SendInput) | type | ×1 | ×1 |  | `src/pi/service/turnControl.ts:48-54` |
| [`TURN_CONTROL_METHODS`](#interface-TURN_CONTROL_METHODS) | constant | ×1 | ×4 | The service methods of the `Engine` operations of the same name. `send` takes `{ id, text, images, delivery?,… | `src/pi/service/turnControl.ts:39-44` |
| [`default`](#interface-default) | unknown | ×1 | ×1 |  | `src/pi/service/turnControl.ts:88` |
| [`Delivery`](#interface-Delivery) | type | ×0 | ×0 |  | `src/pi/service/turnControl.ts:46` |

<a id="interface-TurnControl"></a>

**`TurnControl`** · `src/pi/service/turnControl.ts:101-272` · class · ×3 files · ×4 uses

```ts
export class TurnControl
```

<a id="interface-SendInput"></a>

**`SendInput`** · `src/pi/service/turnControl.ts:48-54` · type · ×1 files · ×1 uses

```ts
export type SendInput
```

<a id="interface-TURN_CONTROL_METHODS"></a>

**`TURN_CONTROL_METHODS`** · `src/pi/service/turnControl.ts:39-44` · constant · ×1 files · ×4 uses

```ts
export const TURN_CONTROL_METHODS
```

The service methods of the `Engine` operations of the same name. `send` takes `{ id, text, images, delivery?,
outputSchema? }`: the message's text parts joined, its image parts as they are (the engine refuses what is not
supported first); `outputSchema` goes to Pi inside the prompt (`../structuredOutput.ts`).

<a id="interface-default"></a>

**`default`** · `src/pi/service/turnControl.ts:88` · unknown · ×1 files · ×1 uses

<a id="interface-Delivery"></a>

**`Delivery`** · `src/pi/service/turnControl.ts:46` · type · ×0 files · ×0 uses

```ts
export type Delivery
```
