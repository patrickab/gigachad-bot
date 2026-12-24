# `packages/harness-bridge/src/pi/service/turnControl.ts`

Handles messages sent to a session: start a turn, steer the running one, queue a follow-up or interrupt.

A steer is a message the agent reads during its running turn; a follow-up waits and becomes the next turn. This module decides where each message goes and keeps the list of messages the agent has not read yet. It also adds up what a session's completed turns used.

Consumes:
- The shared session state, which runs the turns and tells when one ends
- Pi's queue updates, which show which steers were read

Provides:
- Sending in all three ways, waiting for a turn's result, interrupting and the list of pending messages
- The summed token usage and cost of a session's completed turns
- An event with the new list whenever the pending messages change
- A signal right before an interrupt empties Pi's queue, so injected context can be kept

Invariants:
- Follow-ups are held here and never in Pi's own queue, each with its turn id fixed when it was queued
- A steer is sent between two Pi events, so it cannot race the check that ends the turn
- An interrupt drops all pending messages and empties Pi's queue before it aborts, so nothing starts or is read after the stop
- The usage sum leaves the running turn out by its key: between two steps its messages read as a completed turn

State:
- Pending messages and dropped turns per session, in memory; a service restart forgets held follow-ups

Facts:
- The usage sum builds the conversation once for all turns
- The turn key is chosen here for every send, so a caller that repeats a send after a lost answer gives the agent the message twice
- After a service crash no event says that the pending messages are gone
- A steer whose turn already ended becomes a turn of its own
- A plain send during a running turn is refused, not queued
- A turn still starting is cancelled before Pi sees it, so the file never names it
- Held follow-ups count as busy, so a newer client does not replace the service meanwhile
- An output schema travels inside the prompt text; the pending list shows the text without it

## Directory

- [`packages/harness-bridge/src/pi/service/`](../service.md)

## Imports

- [`packages/harness-bridge/src/pi/ids.ts`](../ids.ts.md)
- [`packages/harness-bridge/src/pi/piExtension.ts`](../piExtension.ts.md)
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
- [`packages/harness-bridge/src/pi/service/dialogs.ts`](dialogs.ts.md)
- [`packages/harness-bridge/src/pi/service/injectedContext.ts`](injectedContext.ts.md)
- [`packages/harness-bridge/src/pi/service/lifecycle.ts`](lifecycle.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TurnControl`](#interface-TurnControl) | class | ×3 | ×4 |  | `packages/harness-bridge/src/pi/service/turnControl.ts:137-397` |
| [`PendingInput`](#interface-PendingInput) | type | ×1 | ×2 | `message`: the id of a pending message. | `packages/harness-bridge/src/pi/service/turnControl.ts:77` |
| [`SendInput`](#interface-SendInput) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/turnControl.ts:68-74` |
| [`TURN_CONTROL_METHODS`](#interface-TURN_CONTROL_METHODS) | constant | ×1 | ×7 | The service methods of the `Engine` operations of the same name. `send` takes `{ id, text, images, delivery?,… | `packages/harness-bridge/src/pi/service/turnControl.ts:54-62` |
| [`WireImage`](#interface-WireImage) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/turnControl.ts:64` |
| [`default`](#interface-default) | unknown | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/turnControl.ts:124` |
| [`isSteerOpening`](#interface-isSteerOpening) | function | ×1 | ×1 | Whether `event` is the engine's extension asking for the held steers, not a dialog for the user. | `packages/harness-bridge/src/pi/service/turnControl.ts:400-402` |
| [`piImagesOf`](#interface-piImagesOf) | function | ×1 | ×1 | Pi takes images as base64. | `packages/harness-bridge/src/pi/service/turnControl.ts:133-135` |
| [`Delivery`](#interface-Delivery) | type | ×0 | ×0 |  | `packages/harness-bridge/src/pi/service/turnControl.ts:66` |

<a id="interface-TurnControl"></a>

**`TurnControl`** · `packages/harness-bridge/src/pi/service/turnControl.ts:137-397` · class · ×3 files · ×4 uses

```ts
export class TurnControl
```

<a id="interface-PendingInput"></a>

**`PendingInput`** · `packages/harness-bridge/src/pi/service/turnControl.ts:77` · type · ×1 files · ×2 uses

```ts
export type PendingInput
```

`message`: the id of a pending message.

<a id="interface-SendInput"></a>

**`SendInput`** · `packages/harness-bridge/src/pi/service/turnControl.ts:68-74` · type · ×1 files · ×1 uses

```ts
export type SendInput
```

<a id="interface-TURN_CONTROL_METHODS"></a>

**`TURN_CONTROL_METHODS`** · `packages/harness-bridge/src/pi/service/turnControl.ts:54-62` · constant · ×1 files · ×7 uses

```ts
export const TURN_CONTROL_METHODS
```

The service methods of the `Engine` operations of the same name. `send` takes `{ id, text, images, delivery?,
outputSchema? }`: the message's text parts joined, its image parts as they are (the engine refuses what is not
supported first); `outputSchema` goes to Pi inside the prompt (`../structuredOutput.ts`).

<a id="interface-WireImage"></a>

**`WireImage`** · `packages/harness-bridge/src/pi/service/turnControl.ts:64` · type · ×1 files · ×1 uses

```ts
export type WireImage
```

<a id="interface-default"></a>

**`default`** · `packages/harness-bridge/src/pi/service/turnControl.ts:124` · unknown · ×1 files · ×1 uses

<a id="interface-isSteerOpening"></a>

**`isSteerOpening`** · `packages/harness-bridge/src/pi/service/turnControl.ts:400-402` · function · ×1 files · ×1 uses

```ts
export function isSteerOpening(event: PiRecord): boolean
```

Whether `event` is the engine's extension asking for the held steers, not a dialog for the user.

<a id="interface-piImagesOf"></a>

**`piImagesOf`** · `packages/harness-bridge/src/pi/service/turnControl.ts:133-135` · function · ×1 files · ×1 uses

```ts
export function piImagesOf(images: WireImage[]): PiImageBlock[]
```

Pi takes images as base64.

<a id="interface-Delivery"></a>

**`Delivery`** · `packages/harness-bridge/src/pi/service/turnControl.ts:66` · type · ×0 files · ×0 uses

```ts
export type Delivery
```
