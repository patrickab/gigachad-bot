# `packages/harness-bridge/src/pi/service/turnControl.ts`

The Pi service's turn control: `send` with every delivery, `awaitTurn`, `interrupt`, `pendingMessages` and the…

## Directory

- [`packages/harness-bridge/src/pi/service/`](../service.md)

## Imports

- [`packages/harness-bridge/src/pi/ids.ts`](../ids.ts.md)
- [`packages/harness-bridge/src/pi/piProcess.ts`](../piProcess.ts.md)
- [`packages/harness-bridge/src/pi/service/liveSession.ts`](liveSession.ts.md)
- [`packages/harness-bridge/src/pi/service/server.ts`](server.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)
- [`packages/harness-bridge/src/pi/service/sessions.ts`](sessions.ts.md)
- [`packages/harness-bridge/src/pi/structuredOutput.ts`](../structuredOutput.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/engine.ts`](../engine.ts.md)
- [`packages/harness-bridge/src/pi/service/injectedContext.ts`](injectedContext.ts.md)
- [`packages/harness-bridge/src/pi/service/lifecycle.ts`](lifecycle.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TurnControl`](#interface-TurnControl) | class | ×3 | ×4 |  | `packages/harness-bridge/src/pi/service/turnControl.ts:101-272` |
| [`SendInput`](#interface-SendInput) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/turnControl.ts:48-54` |
| [`TURN_CONTROL_METHODS`](#interface-TURN_CONTROL_METHODS) | constant | ×1 | ×4 | The service methods of the `Engine` operations of the same name. `send` takes `{ id, text, images, delivery?,… | `packages/harness-bridge/src/pi/service/turnControl.ts:39-44` |
| [`default`](#interface-default) | unknown | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/turnControl.ts:88` |
| [`Delivery`](#interface-Delivery) | type | ×0 | ×0 |  | `packages/harness-bridge/src/pi/service/turnControl.ts:46` |

<a id="interface-TurnControl"></a>

**`TurnControl`** · `packages/harness-bridge/src/pi/service/turnControl.ts:101-272` · class · ×3 files · ×4 uses

```ts
export class TurnControl
```

<a id="interface-SendInput"></a>

**`SendInput`** · `packages/harness-bridge/src/pi/service/turnControl.ts:48-54` · type · ×1 files · ×1 uses

```ts
export type SendInput
```

<a id="interface-TURN_CONTROL_METHODS"></a>

**`TURN_CONTROL_METHODS`** · `packages/harness-bridge/src/pi/service/turnControl.ts:39-44` · constant · ×1 files · ×4 uses

```ts
export const TURN_CONTROL_METHODS
```

The service methods of the `Engine` operations of the same name. `send` takes `{ id, text, images, delivery?,
outputSchema? }`: the message's text parts joined, its image parts as they are (the engine refuses what is not
supported first); `outputSchema` goes to Pi inside the prompt (`../structuredOutput.ts`).

<a id="interface-default"></a>

**`default`** · `packages/harness-bridge/src/pi/service/turnControl.ts:88` · unknown · ×1 files · ×1 uses

<a id="interface-Delivery"></a>

**`Delivery`** · `packages/harness-bridge/src/pi/service/turnControl.ts:46` · type · ×0 files · ×0 uses

```ts
export type Delivery
```
