# `src/frontend/features/pi/resync.ts`

Resync of one session on the shared pi-host socket (M2, M22).

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/features/pi/protocol.ts`](protocol.ts.md)

## Imported by

- [`src/frontend/features/pi/liveSession.ts`](liveSession.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SessionResync`](#interface-SessionResync) | class | ×1 | ×2 | Resync state of one session; `send` writes a frame to the shared socket, false while it is down. | `src/frontend/features/pi/resync.ts:80-186` |
| [`FrameVerdict`](#interface-FrameVerdict) | interface | ×0 | ×0 | What the session hook does with a host frame. | `src/frontend/features/pi/resync.ts:72-77` |
| [`ResyncGuard`](#interface-ResyncGuard) | interface | ×0 | ×0 | One resync in flight; triggers during the flight collapse into one follow-up. | `src/frontend/features/pi/resync.ts:18-27` |
| [`createResyncGuard`](#interface-createResyncGuard) | function | ×0 | ×0 |  | `src/frontend/features/pi/resync.ts:29-64` |

<a id="interface-SessionResync"></a>

**`SessionResync`** · `src/frontend/features/pi/resync.ts:80-186` · class · ×1 files · ×2 uses

```ts
export class SessionResync
```

Resync state of one session; `send` writes a frame to the shared socket, false while it is down.

<a id="interface-FrameVerdict"></a>

**`FrameVerdict`** · `src/frontend/features/pi/resync.ts:72-77` · interface · ×0 files · ×0 uses

```ts
export interface FrameVerdict
```

What the session hook does with a host frame.

<a id="interface-ResyncGuard"></a>

**`ResyncGuard`** · `src/frontend/features/pi/resync.ts:18-27` · interface · ×0 files · ×0 uses

```ts
export interface ResyncGuard
```

One resync in flight; triggers during the flight collapse into one follow-up.

<a id="interface-createResyncGuard"></a>

**`createResyncGuard`** · `src/frontend/features/pi/resync.ts:29-64` · function · ×0 files · ×0 uses

```ts
export function createResyncGuard(): ResyncGuard
```
