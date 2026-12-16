# `src/frontend/features/learn/bridge.ts`

?

## Directory

- [`src/frontend/features/learn/`](../learn.md)

## Imports

- [`src/frontend/lib/domain/types.ts`](../../lib/domain/types.ts.md)
- [`src/frontend/packages/chat-ui/src/learn-protocol.ts`](../../packages/chat-ui/src/learn-protocol.ts.md)

## Imported by

- [`src/frontend/features/learn/LearnProvider.tsx`](LearnProvider.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LearnBridge`](#interface-LearnBridge) | interface | ×1 | ×5 |  | `src/frontend/features/learn/bridge.ts:52-71` |
| [`LearnDrive`](#interface-LearnDrive) | type | ×1 | ×2 | Whether the shell may drive the frame: `"waiting"` until the frame's `ready`, `"matched"` when it speaks this shell's… | `src/frontend/features/learn/bridge.ts:31` |
| [`LearnDriveMessage`](#interface-LearnDriveMessage) | type | ×1 | ×4 |  | `src/frontend/features/learn/bridge.ts:35` |
| [`LearnFrameState`](#interface-LearnFrameState) | type | ×1 | ×2 | The kept state of one replayed frame message type: the latest message, or the latest one per session for… | `src/frontend/features/learn/bridge.ts:38-40` |
| [`createLearnBridge`](#interface-createLearnBridge) | function | ×1 | ×1 | The shell's side of the learn protocol (`@gigachad/chat-ui/learn-protocol`), free of DOM and React. | `src/frontend/features/learn/bridge.ts:189-305` |
| [`LearnBridgeHost`](#interface-LearnBridgeHost) | interface | ×0 | ×0 | What the shell does with the frame's side of the protocol. | `src/frontend/features/learn/bridge.ts:43-50` |
| [`LearnDriveMessageType`](#interface-LearnDriveMessageType) | type | ×0 | ×0 | Shell messages that need drive mode, the ones features send. Handshake, theme and navigation stay the bridge's own. | `src/frontend/features/learn/bridge.ts:34` |
| [`NAVIGATION_ACK_MS`](#interface-NAVIGATION_ACK_MS) | constant | ×0 | ×0 | A navigation waits this long for the frame to report its view before reports count as the user's own navigation again. | `src/frontend/features/learn/bridge.ts:25` |
| [`parseFrameMessage`](#interface-parseFrameMessage) | function | ×0 | ×0 | A frame message on the learn channel with the fields its type needs (and only those), null for anything else. | `src/frontend/features/learn/bridge.ts:146-151` |

<a id="interface-LearnBridge"></a>

**`LearnBridge`** · `src/frontend/features/learn/bridge.ts:52-71` · interface · ×1 files · ×5 uses

```ts
export interface LearnBridge
```

<a id="interface-LearnDrive"></a>

**`LearnDrive`** · `src/frontend/features/learn/bridge.ts:31` · type · ×1 files · ×2 uses

```ts
export type LearnDrive
```

Whether the shell may drive the frame: `"waiting"` until the frame's `ready`, `"matched"` when it speaks this shell's
protocol version, `"mismatch"` when it does not (LearnHarness runs an older or newer bundle and needs a restart).

<a id="interface-LearnDriveMessage"></a>

**`LearnDriveMessage`** · `src/frontend/features/learn/bridge.ts:35` · type · ×1 files · ×4 uses

```ts
export type LearnDriveMessage
```

<a id="interface-LearnFrameState"></a>

**`LearnFrameState`** · `src/frontend/features/learn/bridge.ts:38-40` · type · ×1 files · ×2 uses

```ts
export type LearnFrameState<Type extends LearnStateType>
```

The kept state of one replayed frame message type: the latest message, or the latest one per session for `"per-session"` state.

<a id="interface-createLearnBridge"></a>

**`createLearnBridge`** · `src/frontend/features/learn/bridge.ts:189-305` · function · ×1 files · ×1 uses

```ts
export function createLearnBridge(initialTheme: LearnTheme): LearnBridge
```

The shell's side of the learn protocol (`@gigachad/chat-ui/learn-protocol`), free of DOM and React.

- Answers every `ready` with `hello`, the theme and this shell's protocol version, then navigates the frame to the wanted view
- Drive mode (`drive()`) only when the frame's `ready` carries the same version: drive messages (`send`) need it,
  theme and navigation work at any version
- Keeps the frame's replayed state (`IS_STATE`) since its last `ready`, hands its events to `onEvent` listeners.
  Malformed frame messages are dropped (`parseFrameMessage`). A frame at another version feeds only its `view`: what
  its other messages mean may have changed
- Switches views by message only (`open-session`, `new-session`, `open-home`), skipped when the frame already shows the view
- A `view` report that disagrees with the wanted view is the user's own navigation inside the frame, unless it arrives
  while the frame still catches up with our last navigation

<a id="interface-LearnBridgeHost"></a>

**`LearnBridgeHost`** · `src/frontend/features/learn/bridge.ts:43-50` · interface · ×0 files · ×0 uses

```ts
export interface LearnBridgeHost
```

What the shell does with the frame's side of the protocol.

<a id="interface-LearnDriveMessageType"></a>

**`LearnDriveMessageType`** · `src/frontend/features/learn/bridge.ts:34` · type · ×0 files · ×0 uses

```ts
export type LearnDriveMessageType
```

Shell messages that need drive mode, the ones features send. Handshake, theme and navigation stay the bridge's own.

<a id="interface-NAVIGATION_ACK_MS"></a>

**`NAVIGATION_ACK_MS`** · `src/frontend/features/learn/bridge.ts:25` · constant · ×0 files · ×0 uses

```ts
export const NAVIGATION_ACK_MS
```

A navigation waits this long for the frame to report its view before reports count as the user's own navigation again.

<a id="interface-parseFrameMessage"></a>

**`parseFrameMessage`** · `src/frontend/features/learn/bridge.ts:146-151` · function · ×0 files · ×0 uses

```ts
export function parseFrameMessage(data: unknown): LearnFrameMessage | null
```

A frame message on the learn channel with the fields its type needs (and only those), null for anything else.
