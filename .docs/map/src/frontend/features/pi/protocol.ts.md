# `src/frontend/features/pi/protocol.ts`

Types of the pi-host WebSocket frames the browser reads and sends, plus Pi RPC answer shapes.

Frames carry raw Pi stdout records (PiRecord) inside a gigachad envelope (attached, resync, pi, ui_closed, replay_*, lock_held, exit, error).

Consumes:
- transcript.ts entry types
- types.ts Pi shapes

Provides:
- HostFrame
- ClientFrame (attach, detach, resync, command)
- PiResponse and PiCommandData per RPC command
- PiSessionStats

Facts:
- Raw Pi RPC commands are forwarded in a command frame; no gigachad command layer

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/features/pi/transcript.ts`](transcript.ts.md)
- [`src/frontend/features/pi/types.ts`](types.ts.md)

## Imported by

- [`src/frontend/features/pi/PiTopBar.tsx`](PiTopBar.tsx.md)
- [`src/frontend/features/pi/liveSession.ts`](liveSession.ts.md)
- [`src/frontend/features/pi/piSocket.ts`](piSocket.ts.md)
- [`src/frontend/features/pi/resync.ts`](resync.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`HostFrame`](#interface-HostFrame) | type | ×3 | ×5 | A frame pi-host sends about one session (`pi-host/src/supervisor/session.ts`). | `src/frontend/features/pi/protocol.ts:18-27` |
| [`ClientFrame`](#interface-ClientFrame) | type | ×2 | ×4 | A frame the browser sends about one session. | `src/frontend/features/pi/protocol.ts:30` |
| [`PiSessionStats`](#interface-PiSessionStats) | interface | ×2 | ×5 | `get_session_stats` data the top bar reads: the session's cost and the current context window use (F3). | `src/frontend/features/pi/protocol.ts:33-43` |
| [`AttachedUi`](#interface-AttachedUi) | interface | ×1 | ×1 | pi-host's view of the session's open UI when a client attaches (M3). | `src/frontend/features/pi/protocol.ts:9-15` |
| [`PiRecord`](#interface-PiRecord) | type | ×1 | ×3 | One Pi stdout record; records the browser does not read stay inert. | `src/frontend/features/pi/protocol.ts:6` |
| [`PiResponse`](#interface-PiResponse) | type | ×1 | ×6 | Pi's answer to the RPC command `C`. | `src/frontend/features/pi/protocol.ts:56-58` |

<a id="interface-HostFrame"></a>

**`HostFrame`** · `src/frontend/features/pi/protocol.ts:18-27` · type · ×3 files · ×5 uses

```ts
export type HostFrame
```

A frame pi-host sends about one session (`pi-host/src/supervisor/session.ts`).

<a id="interface-ClientFrame"></a>

**`ClientFrame`** · `src/frontend/features/pi/protocol.ts:30` · type · ×2 files · ×4 uses

```ts
export type ClientFrame
```

A frame the browser sends about one session.

<a id="interface-PiSessionStats"></a>

**`PiSessionStats`** · `src/frontend/features/pi/protocol.ts:33-43` · interface · ×2 files · ×5 uses

```ts
export interface PiSessionStats
```

`get_session_stats` data the top bar reads: the session's cost and the current context window use (F3).

<a id="interface-AttachedUi"></a>

**`AttachedUi`** · `src/frontend/features/pi/protocol.ts:9-15` · interface · ×1 files · ×1 uses

```ts
export interface AttachedUi
```

pi-host's view of the session's open UI when a client attaches (M3).

<a id="interface-PiRecord"></a>

**`PiRecord`** · `src/frontend/features/pi/protocol.ts:6` · type · ×1 files · ×3 uses

```ts
export type PiRecord
```

One Pi stdout record; records the browser does not read stay inert.

<a id="interface-PiResponse"></a>

**`PiResponse`** · `src/frontend/features/pi/protocol.ts:56-58` · type · ×1 files · ×6 uses

```ts
export type PiResponse<C extends string = string>
```

Pi's answer to the RPC command `C`.
