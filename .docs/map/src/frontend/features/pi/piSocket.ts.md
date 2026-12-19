# `src/frontend/features/pi/piSocket.ts`

The page's single shared WebSocket to pi-host (/api/pi/ws) with per-session subscribers and reconnect.

Consumes:
- host frames from pi-host via backend relay

Provides:
- subscribePiSession
- observePiSocket
- sendPiCommand
- sendPiFrame

State:
- Module-level subscriber map, socket, retry timers

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/features/pi/protocol.ts`](protocol.ts.md)
- [`src/frontend/lib/backend/urls.ts`](../../lib/backend/urls.ts.md)

## Imported by

- [`src/frontend/features/factory/useFactoryTasks.ts`](../factory/useFactoryTasks.ts.md)
- [`src/frontend/features/pi/liveSession.ts`](liveSession.ts.md)
- [`src/frontend/features/pi/sessionStore.ts`](sessionStore.ts.md)
- [`src/frontend/features/pi/useBrainstorm.ts`](useBrainstorm.ts.md)
- [`src/frontend/features/pi/useFastLaneTasks.ts`](useFastLaneTasks.ts.md)
- [`src/frontend/features/pi/useSessionFile.ts`](useSessionFile.ts.md)
- [`src/frontend/features/pi/useSessionWaves.ts`](useSessionWaves.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`observePiSocket`](#interface-observePiSocket) | function | ×6 | ×6 | Watch the socket's traffic. With `hold` the socket also stays connected while nothing is attached, so host events keep… | `src/frontend/features/pi/piSocket.ts:139-156` |
| [`HostEvent`](#interface-HostEvent) | type | ×3 | ×3 | A host frame about no single session, e.g. `{type: "sessions_changed", sessionPaths}`. | `src/frontend/features/pi/piSocket.ts:15` |
| [`sendPiCommand`](#interface-sendPiCommand) | function | ×1 | ×2 | Forward one raw Pi RPC command to the session. False while the socket is down. | `src/frontend/features/pi/piSocket.ts:159-161` |
| [`sendPiFrame`](#interface-sendPiFrame) | function | ×1 | ×1 | Send a session frame (`resync`, `attach`, `detach`). False while the socket is down. | `src/frontend/features/pi/piSocket.ts:164-166` |
| [`subscribePiSession`](#interface-subscribePiSession) | function | ×1 | ×1 | Watch one session: attaches it (now or once connected) and reports frames and socket status. Returns the unsubscribe,… | `src/frontend/features/pi/piSocket.ts:123-136` |
| [`SessionSubscriber`](#interface-SessionSubscriber) | interface | ×0 | ×0 |  | `src/frontend/features/pi/piSocket.ts:19-26` |
| [`SocketObserver`](#interface-SocketObserver) | interface | ×0 | ×0 | Sees the socket's traffic without attaching anything. | `src/frontend/features/pi/piSocket.ts:29-34` |
| [`SocketStatus`](#interface-SocketStatus) | type | ×0 | ×0 |  | `src/frontend/features/pi/piSocket.ts:17` |

<a id="interface-observePiSocket"></a>

**`observePiSocket`** · `src/frontend/features/pi/piSocket.ts:139-156` · function · ×6 files · ×6 uses

```ts
export function observePiSocket(observer: SocketObserver, { hold = false }: { hold?: boolean } = {}): () => void
```

Watch the socket's traffic. With `hold` the socket also stays connected while nothing is attached, so host events keep arriving. Returns the unobserve.

<a id="interface-HostEvent"></a>

**`HostEvent`** · `src/frontend/features/pi/piSocket.ts:15` · type · ×3 files · ×3 uses

```ts
export type HostEvent
```

A host frame about no single session, e.g. `{type: "sessions_changed", sessionPaths}`.

<a id="interface-sendPiCommand"></a>

**`sendPiCommand`** · `src/frontend/features/pi/piSocket.ts:159-161` · function · ×1 files · ×2 uses

```ts
export function sendPiCommand(sessionId: string, command: Record<string, unknown>): boolean
```

Forward one raw Pi RPC command to the session. False while the socket is down.

<a id="interface-sendPiFrame"></a>

**`sendPiFrame`** · `src/frontend/features/pi/piSocket.ts:164-166` · function · ×1 files · ×1 uses

```ts
export function sendPiFrame(frame: ClientFrame): boolean
```

Send a session frame (`resync`, `attach`, `detach`). False while the socket is down.

<a id="interface-subscribePiSession"></a>

**`subscribePiSession`** · `src/frontend/features/pi/piSocket.ts:123-136` · function · ×1 files · ×1 uses

```ts
export function subscribePiSession(sessionId: string, subscriber: SessionSubscriber): () => void
```

Watch one session: attaches it (now or once connected) and reports frames and socket status. Returns the unsubscribe, which detaches it.

<a id="interface-SessionSubscriber"></a>

**`SessionSubscriber`** · `src/frontend/features/pi/piSocket.ts:19-26` · interface · ×0 files · ×0 uses

```ts
export interface SessionSubscriber
```

<a id="interface-SocketObserver"></a>

**`SocketObserver`** · `src/frontend/features/pi/piSocket.ts:29-34` · interface · ×0 files · ×0 uses

```ts
export interface SocketObserver
```

Sees the socket's traffic without attaching anything.

<a id="interface-SocketStatus"></a>

**`SocketStatus`** · `src/frontend/features/pi/piSocket.ts:17` · type · ×0 files · ×0 uses

```ts
export type SocketStatus
```
