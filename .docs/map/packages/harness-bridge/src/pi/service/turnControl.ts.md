# `packages/harness-bridge/src/pi/service/turnControl.ts`

Handles messages sent to a session: start a turn, steer the running one, queue a follow-up or interrupt.

A steer is a message the agent reads during its running turn; a follow-up waits and becomes the next turn. This module decides where each message goes and keeps the list of messages the agent has not read yet. It also answers how turns ended and what the ended ones used in total.

Consumes:
- The shared session state, which runs the turns, tells when one ends and gives a session's conversation
- Pi's queue updates, which show which steers were read

Provides:
- Sending in all three ways, waiting for a turn's result, interrupting and the list of pending messages
- The token and cost sums of a session's completed turns, from one build of its conversation
- An event with the new list whenever the pending messages change
- A signal right before an interrupt empties Pi's queue, so injected context can be kept

Invariants:
- Follow-ups are held here and never in Pi's own queue, each with its turn id fixed when it was queued
- A steer is sent between two Pi events, so it cannot race the end of the turn
- An interrupt drops all pending messages and empties Pi's queue before it aborts, so nothing starts or is read after the stop
- The session sums leave the running turn out by its key, not by its result: between two steps its messages read as a completed turn

State:
- Pending messages and dropped turns per session, in memory; a service restart forgets held follow-ups

Facts:
- A steer whose turn already ended becomes a turn of its own
- A plain send during a running turn is refused, not queued
- A turn still starting is cancelled before Pi sees it, so the file never names it
- Held follow-ups count as busy, so a newer client does not replace the service meanwhile
- An output schema travels inside the prompt text; the pending list shows the text without it

## Directory

- [`packages/harness-bridge/src/pi/service/`](../service.md)

## Imports

- [`packages/harness-bridge/src/pi/ids.ts`](../ids.ts.md)
- [`packages/harness-bridge/src/pi/piProcess.ts`](../piProcess.ts.md)
- [`packages/harness-bridge/src/pi/service/liveSession.ts`](liveSession.ts.md)
- [`packages/harness-bridge/src/pi/service/server.ts`](server.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)
- [`packages/harness-bridge/src/pi/service/sessions.ts`](sessions.ts.md)
- [`packages/harness-bridge/src/pi/sessionFile.ts`](../sessionFile.ts.md)
- [`packages/harness-bridge/src/pi/structuredOutput.ts`](../structuredOutput.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/engine.ts`](../engine.ts.md)
- [`packages/harness-bridge/src/pi/service/btw.ts`](btw.ts.md)
- [`packages/harness-bridge/src/pi/service/injectedContext.ts`](injectedContext.ts.md)
- [`packages/harness-bridge/src/pi/service/lifecycle.ts`](lifecycle.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TurnControl`](#interface-TurnControl) | class | ×3 | ×4 |  | `packages/harness-bridge/src/pi/service/turnControl.ts:104-275` |
| [`SendInput`](#interface-SendInput) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/turnControl.ts:51-57` |
| [`TURN_CONTROL_METHODS`](#interface-TURN_CONTROL_METHODS) | constant | ×1 | ×4 | The service methods of the `Engine` operations of the same name. `send` takes `{ id, text, images, delivery?,… | `packages/harness-bridge/src/pi/service/turnControl.ts:40-45` |
| [`WireImage`](#interface-WireImage) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/turnControl.ts:47` |
| [`default`](#interface-default) | unknown | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/turnControl.ts:91` |
| [`piImagesOf`](#interface-piImagesOf) | function | ×1 | ×1 | Pi takes images as base64. | `packages/harness-bridge/src/pi/service/turnControl.ts:100-102` |
| [`Delivery`](#interface-Delivery) | type | ×0 | ×0 |  | `packages/harness-bridge/src/pi/service/turnControl.ts:49` |

<a id="interface-TurnControl"></a>

**`TurnControl`** · `packages/harness-bridge/src/pi/service/turnControl.ts:104-275` · class · ×3 files · ×4 uses

```ts
export class TurnControl
```

<a id="interface-SendInput"></a>

**`SendInput`** · `packages/harness-bridge/src/pi/service/turnControl.ts:51-57` · type · ×1 files · ×1 uses

```ts
export type SendInput
```

<a id="interface-TURN_CONTROL_METHODS"></a>

**`TURN_CONTROL_METHODS`** · `packages/harness-bridge/src/pi/service/turnControl.ts:40-45` · constant · ×1 files · ×4 uses

```ts
export const TURN_CONTROL_METHODS
```

The service methods of the `Engine` operations of the same name. `send` takes `{ id, text, images, delivery?,
outputSchema? }`: the message's text parts joined, its image parts as they are (the engine refuses what is not
supported first); `outputSchema` goes to Pi inside the prompt (`../structuredOutput.ts`).

<a id="interface-WireImage"></a>

**`WireImage`** · `packages/harness-bridge/src/pi/service/turnControl.ts:47` · type · ×1 files · ×1 uses

```ts
export type WireImage
```

<a id="interface-default"></a>

**`default`** · `packages/harness-bridge/src/pi/service/turnControl.ts:91` · unknown · ×1 files · ×1 uses

<a id="interface-piImagesOf"></a>

**`piImagesOf`** · `packages/harness-bridge/src/pi/service/turnControl.ts:100-102` · function · ×1 files · ×1 uses

```ts
export function piImagesOf(images: WireImage[]): PiImageBlock[]
```

Pi takes images as base64.

<a id="interface-Delivery"></a>

**`Delivery`** · `packages/harness-bridge/src/pi/service/turnControl.ts:49` · type · ×0 files · ×0 uses

```ts
export type Delivery
```
