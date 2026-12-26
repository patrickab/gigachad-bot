# `packages/harness-bridge/src/pi/service/turnControl.ts`

Handles messages sent to a session: start a turn, steer the running one, queue a follow-up or interrupt.

A steer is a message the agent reads during its running turn; a follow-up waits and becomes a later turn. This module decides where each message goes and holds the unread ones itself, so the user can still take one back or turn a follow-up into a steer. It also adds up what a session's completed turns used.

Consumes:
- The shared session state, which runs the turns and tells when one ends
- The engine extension's ask for steers right before each next model call, during which Pi waits for the answer
- Pi's queue updates, which show when the steers handed over were read
- Pi's answer to emptying its queue, which lists the user texts it dropped
- The step hook group's decision for an opening it kept

Provides:
- Sending in all three ways, waiting for a turn's result, and interrupting
- The list of pending messages, taking one back with its content, and an event with the new list whenever it changes, also after a service crash, when crash recovery has the empty list announced
- The summed token usage and cost of a session's completed turns
- A signal right before Pi's queue is emptied for an interrupt, so injected context can be kept
- A steer opening another group can keep and answer later: `continue` with an optional message queued as a steer, or `stop`, which hands no steer over

Invariants:
- Unread messages are held here, not in Pi's queue, until Pi asks for steers or a turn starts with them: Pi's queue lets none be taken back
- Pi's ask is answered after one second at the latest, since a steered command may wait for Pi to get idle, which it cannot while it waits here
- An interrupt drops all pending messages and empties Pi's queue before it aborts, so nothing held starts or is read after the stop
- While a turn runs, interrupt, steer and follow-up act without a read before: reads finish in any order, and a message sent after the stop would be dropped by it
- No steers are handed over while Pi holds an unread injected context or the turn is being interrupted
- The usage sum leaves the running turn out by its key: between two steps its messages read as a completed turn
- An interrupt's requests to Pi run inside the live session's stop limit, so a Pi that ignores the abort cannot keep it waiting

State:
- Held and handed-over messages, and results of follow-ups that got no turn, per session in memory; a service restart forgets them

Facts:
- Pi may take a steer only after its turn was interrupted, when an extension's input handler is slow: the queue is then emptied again, or the run it started is aborted
- A later turn's steer dropped by that second emptying is held again only when Pi lists its text as dropped: one Pi has read or still prepares would reach the agent twice
- A dropped steer whose text an extension rewrote or Pi expanded is not recognised in that list and is lost
- Held steers go to Pi merged into one prompt; a slash command, a skill block or a message with an output schema goes alone
- Steers a turn left unread start the next turn, before any follow-up, unless an interrupt or the exit of the Pi process dropped them
- A steer sent to an idle session starts a turn; a plain send during a running turn is refused, not queued
- A follow-up has its turn id from the moment it is queued; turned into a steer, that id answers with the running turn's result, unless that turn ends without reading it and it starts the next one as the oldest steer
- Steers handed over stay listed until Pi read them, and taking one back is then refused as a conflict
- A steer Pi rejects raises an error notice in the session
- Held messages whose turn cannot start are not held again or retried: the turn ends failed and one error notice per message names its text and the reason
- A notice of a turn that could not start can name a turn the session file does not hold
- A send carries no key of the caller's, so repeating one after a lost answer gives the agent the message twice, except a plain send repeated while its turn still runs, which is refused
- A turn still starting is cancelled before Pi sees it, so the file never names it
- Held messages count as busy, a check the service consults before a newer client may replace it; a message is held only behind a recorded running turn, so the running-turn check already covers it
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
- [`packages/harness-bridge/src/pi/service/stepHooks.ts`](stepHooks.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TurnControl`](#interface-TurnControl) | class | ×4 | ×5 |  | `packages/harness-bridge/src/pi/service/turnControl.ts:153-467` |
| [`PendingInput`](#interface-PendingInput) | type | ×1 | ×2 | `message`: the id of a pending message. | `packages/harness-bridge/src/pi/service/turnControl.ts:90` |
| [`SendInput`](#interface-SendInput) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/turnControl.ts:81-87` |
| [`TURN_CONTROL_METHODS`](#interface-TURN_CONTROL_METHODS) | constant | ×1 | ×7 | The service methods of the `Engine` operations of the same name. `send` takes `{ id, text, images, delivery?,… | `packages/harness-bridge/src/pi/service/turnControl.ts:67-75` |
| [`WireImage`](#interface-WireImage) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/turnControl.ts:77` |
| [`default`](#interface-default) | unknown | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/turnControl.ts:140` |
| [`isSteerOpening`](#interface-isSteerOpening) | function | ×1 | ×1 | Whether `event` is the engine's extension asking for the held steers, not a dialog for the user. | `packages/harness-bridge/src/pi/service/turnControl.ts:470-472` |
| [`piImagesOf`](#interface-piImagesOf) | function | ×1 | ×1 | Pi takes images as base64. | `packages/harness-bridge/src/pi/service/turnControl.ts:149-151` |
| [`Delivery`](#interface-Delivery) | type | ×0 | ×0 |  | `packages/harness-bridge/src/pi/service/turnControl.ts:79` |

<a id="interface-TurnControl"></a>

**`TurnControl`** · `packages/harness-bridge/src/pi/service/turnControl.ts:153-467` · class · ×4 files · ×5 uses

```ts
export class TurnControl
```

<a id="interface-PendingInput"></a>

**`PendingInput`** · `packages/harness-bridge/src/pi/service/turnControl.ts:90` · type · ×1 files · ×2 uses

```ts
export type PendingInput
```

`message`: the id of a pending message.

<a id="interface-SendInput"></a>

**`SendInput`** · `packages/harness-bridge/src/pi/service/turnControl.ts:81-87` · type · ×1 files · ×1 uses

```ts
export type SendInput
```

<a id="interface-TURN_CONTROL_METHODS"></a>

**`TURN_CONTROL_METHODS`** · `packages/harness-bridge/src/pi/service/turnControl.ts:67-75` · constant · ×1 files · ×7 uses

```ts
export const TURN_CONTROL_METHODS
```

The service methods of the `Engine` operations of the same name. `send` takes `{ id, text, images, delivery?,
outputSchema? }`: the message's text parts joined, its image parts as they are (the engine refuses what is not
supported first); `outputSchema` goes to Pi inside the prompt (`../structuredOutput.ts`).

<a id="interface-WireImage"></a>

**`WireImage`** · `packages/harness-bridge/src/pi/service/turnControl.ts:77` · type · ×1 files · ×1 uses

```ts
export type WireImage
```

<a id="interface-default"></a>

**`default`** · `packages/harness-bridge/src/pi/service/turnControl.ts:140` · unknown · ×1 files · ×1 uses

<a id="interface-isSteerOpening"></a>

**`isSteerOpening`** · `packages/harness-bridge/src/pi/service/turnControl.ts:470-472` · function · ×1 files · ×1 uses

```ts
export function isSteerOpening(event: PiRecord): boolean
```

Whether `event` is the engine's extension asking for the held steers, not a dialog for the user.

<a id="interface-piImagesOf"></a>

**`piImagesOf`** · `packages/harness-bridge/src/pi/service/turnControl.ts:149-151` · function · ×1 files · ×1 uses

```ts
export function piImagesOf(images: WireImage[]): PiImageBlock[]
```

Pi takes images as base64.

<a id="interface-Delivery"></a>

**`Delivery`** · `packages/harness-bridge/src/pi/service/turnControl.ts:79` · type · ×0 files · ×0 uses

```ts
export type Delivery
```
