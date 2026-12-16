# `src/frontend/features/pi/liveSession.ts`

One Pi session's live state on the page's shared pi-host socket (`piSocket.ts`): attach, replay, resync, commands,…

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/features/pi/btw.ts`](btw.ts.md)
- [`src/frontend/features/pi/coalescer.ts`](coalescer.ts.md)
- [`src/frontend/features/pi/outbox.ts`](outbox.ts.md)
- [`src/frontend/features/pi/piSocket.ts`](piSocket.ts.md)
- [`src/frontend/features/pi/protocol.ts`](protocol.ts.md)
- [`src/frontend/features/pi/resync.ts`](resync.ts.md)
- [`src/frontend/features/pi/subagents.ts`](subagents.ts.md)
- [`src/frontend/features/pi/transcript.ts`](transcript.ts.md)
- [`src/frontend/features/pi/types.ts`](types.ts.md)
- [`src/frontend/lib/store.ts`](../../lib/store.ts.md)

## Imported by

- [`src/frontend/features/pi/HeldSession.tsx`](HeldSession.tsx.md)
- [`src/frontend/features/pi/PiComposer.tsx`](PiComposer.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](PiTab.tsx.md)
- [`src/frontend/features/pi/sessionStore.ts`](sessionStore.ts.md)
- [`src/frontend/features/pi/usePiRestart.ts`](usePiRestart.ts.md)
- [`src/frontend/features/pi/usePiSession.ts`](usePiSession.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Notice`](#interface-Notice) | interface | ×4 | ×5 |  | `src/frontend/features/pi/liveSession.ts:17-23` |
| [`liveSession`](#interface-liveSession) | function | ×3 | ×4 | The live session of `sessionId`, the same object for the page's life. Nothing is attached until a holder asks. | `src/frontend/features/pi/liveSession.ts:77-81` |
| [`PiSessionEvent`](#interface-PiSessionEvent) | interface | ×2 | ×4 | A run of a session ended, waits on a dialog, or failed (for notifications). | `src/frontend/features/pi/liveSession.ts:48-52` |
| [`QueueMode`](#interface-QueueMode) | type | ×1 | ×2 | How a message sent while a run streams is queued: delivered after the current tool calls, or once the run ends (F4). | `src/frontend/features/pi/liveSession.ts:26` |
| [`liveStatus`](#interface-liveStatus) | function | ×1 | ×2 | Run state of a session some view holds attached, null otherwise (and until its first `attached`). While it reconnects,… | `src/frontend/features/pi/liveSession.ts:84-91` |
| [`observeLiveSessions`](#interface-observeLiveSessions) | function | ×1 | ×1 | `onStatus` after any change `liveStatus` reads, `onEvent` once per run edge, each after the state it describes is… | `src/frontend/features/pi/liveSession.ts:94-97` |
| [`ConnectionStatus`](#interface-ConnectionStatus) | type | ×0 | ×0 |  | `src/frontend/features/pi/liveSession.ts:15` |
| [`LiveSession`](#interface-LiveSession) | type | ×0 | ×0 |  | `src/frontend/features/pi/liveSession.ts:45` |
| [`LiveSessionState`](#interface-LiveSessionState) | interface | ×0 | ×0 |  | `src/frontend/features/pi/liveSession.ts:28-43` |
| [`OPEN_FILE_NOTICE_PREFIX`](#interface-OPEN_FILE_NOTICE_PREFIX) | constant | ×0 | ×0 | An extension's `notify` asking the GUI to open the path that follows instead of showing a notice (C7,… | `src/frontend/features/pi/liveSession.ts:66` |

<a id="interface-Notice"></a>

**`Notice`** · `src/frontend/features/pi/liveSession.ts:17-23` · interface · ×4 files · ×5 uses

```ts
export interface Notice
```

<a id="interface-liveSession"></a>

**`liveSession`** · `src/frontend/features/pi/liveSession.ts:77-81` · function · ×3 files · ×4 uses

```ts
export function liveSession(sessionId: string): LiveSession
```

The live session of `sessionId`, the same object for the page's life. Nothing is attached until a holder asks.

<a id="interface-PiSessionEvent"></a>

**`PiSessionEvent`** · `src/frontend/features/pi/liveSession.ts:48-52` · interface · ×2 files · ×4 uses

```ts
export interface PiSessionEvent
```

A run of a session ended, waits on a dialog, or failed (for notifications).

<a id="interface-QueueMode"></a>

**`QueueMode`** · `src/frontend/features/pi/liveSession.ts:26` · type · ×1 files · ×2 uses

```ts
export type QueueMode
```

How a message sent while a run streams is queued: delivered after the current tool calls, or once the run ends (F4).

<a id="interface-liveStatus"></a>

**`liveStatus`** · `src/frontend/features/pi/liveSession.ts:84-91` · function · ×1 files · ×2 uses

```ts
export function liveStatus(sessionId: string): { running: boolean; waiting: boolean; failed: boolean; contextPercent?: number; cost?: number } | null
```

Run state of a session some view holds attached, null otherwise (and until its first `attached`). While it reconnects, the last known state.

<a id="interface-observeLiveSessions"></a>

**`observeLiveSessions`** · `src/frontend/features/pi/liveSession.ts:94-97` · function · ×1 files · ×1 uses

```ts
export function observeLiveSessions(observer: LiveObserver): () => void
```

`onStatus` after any change `liveStatus` reads, `onEvent` once per run edge, each after the state it describes is applied.

<a id="interface-ConnectionStatus"></a>

**`ConnectionStatus`** · `src/frontend/features/pi/liveSession.ts:15` · type · ×0 files · ×0 uses

```ts
export type ConnectionStatus
```

<a id="interface-LiveSession"></a>

**`LiveSession`** · `src/frontend/features/pi/liveSession.ts:45` · type · ×0 files · ×0 uses

```ts
export type LiveSession
```

<a id="interface-LiveSessionState"></a>

**`LiveSessionState`** · `src/frontend/features/pi/liveSession.ts:28-43` · interface · ×0 files · ×0 uses

```ts
export interface LiveSessionState
```

<a id="interface-OPEN_FILE_NOTICE_PREFIX"></a>

**`OPEN_FILE_NOTICE_PREFIX`** · `src/frontend/features/pi/liveSession.ts:66` · constant · ×0 files · ×0 uses

```ts
export const OPEN_FILE_NOTICE_PREFIX
```

An extension's `notify` asking the GUI to open the path that follows instead of showing a notice (C7, `pi-extensions/files.ts`).
