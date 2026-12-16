# `src/frontend/features/pi/outbox.ts`

?

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/features/pi/transcript.ts`](transcript.ts.md)
- [`src/frontend/features/pi/types.ts`](types.ts.md)

## Imported by

- [`src/frontend/features/pi/HeldMessages.tsx`](HeldMessages.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](PiTab.tsx.md)
- [`src/frontend/features/pi/PiTranscript.tsx`](PiTranscript.tsx.md)
- [`src/frontend/features/pi/liveSession.ts`](liveSession.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`HeldMessage`](#interface-HeldMessage) | interface | ×2 | ×3 |  | `src/frontend/features/pi/outbox.ts:16-26` |
| [`confirmFromTranscript`](#interface-confirmFromTranscript) | function | ×1 | ×2 | Drop the held messages of `sessionId` that Pi's queue snapshot or a user message sent since (one per message) confirms.… | `src/frontend/features/pi/outbox.ts:77-95` |
| [`heldOf`](#interface-heldOf) | function | ×1 | ×1 |  | `src/frontend/features/pi/outbox.ts:39-41` |
| [`hold`](#interface-hold) | function | ×1 | ×1 | Hold a message, oldest first. | `src/frontend/features/pi/outbox.ts:44-48` |
| [`patchHeld`](#interface-patchHeld) | function | ×1 | ×4 | Change a held message, a no-op once it is gone. | `src/frontend/features/pi/outbox.ts:51-55` |
| [`removeHeld`](#interface-removeHeld) | function | ×1 | ×1 |  | `src/frontend/features/pi/outbox.ts:57-61` |
| [`takeBack`](#interface-takeBack) | function | ×1 | ×1 | For the draft after an abort: `queue` (Pi's queue it cleared), then the texts of `taken` (the held messages) it does… | `src/frontend/features/pi/outbox.ts:98-107` |
| [`takeHeld`](#interface-takeHeld) | function | ×1 | ×1 | Empty the session's held messages and return them. | `src/frontend/features/pi/outbox.ts:64-68` |
| [`useHeld`](#interface-useHeld) | function | ×1 | ×1 | The held messages of `sessionId`, re-rendering on change. | `src/frontend/features/pi/outbox.ts:115-117` |
| [`HeldMode`](#interface-HeldMode) | type | ×0 | ×0 |  | `src/frontend/features/pi/outbox.ts:14` |
| [`HeldState`](#interface-HeldState) | type | ×0 | ×0 | Messages sent while a run streams, held in browser memory until pi-host confirms them (queue snapshot or the user… | `src/frontend/features/pi/outbox.ts:13` |
| [`clearOutbox`](#interface-clearOutbox) | function | ×0 | ×0 | Test reset. | `src/frontend/features/pi/outbox.ts:120-123` |

<a id="interface-HeldMessage"></a>

**`HeldMessage`** · `src/frontend/features/pi/outbox.ts:16-26` · interface · ×2 files · ×3 uses

```ts
export interface HeldMessage
```

<a id="interface-confirmFromTranscript"></a>

**`confirmFromTranscript`** · `src/frontend/features/pi/outbox.ts:77-95` · function · ×1 files · ×2 uses

```ts
export function confirmFromTranscript(sessionId: string, { messages, queue }: Pick<Transcript, "messages" | "queue">)
```

Drop the held messages of `sessionId` that Pi's queue snapshot or a user message sent since (one per message) confirms. Each queue item or message confirms one.

<a id="interface-heldOf"></a>

**`heldOf`** · `src/frontend/features/pi/outbox.ts:39-41` · function · ×1 files · ×1 uses

```ts
export function heldOf(sessionId: string): readonly HeldMessage[]
```

<a id="interface-hold"></a>

**`hold`** · `src/frontend/features/pi/outbox.ts:44-48` · function · ×1 files · ×1 uses

```ts
export function hold(sessionId: string, message: Pick<HeldMessage, "text" | "images" | "mode">): HeldMessage
```

Hold a message, oldest first.

<a id="interface-patchHeld"></a>

**`patchHeld`** · `src/frontend/features/pi/outbox.ts:51-55` · function · ×1 files · ×4 uses

```ts
export function patchHeld(sessionId: string, id: string, patch: Partial<Omit<HeldMessage, "id">>)
```

Change a held message, a no-op once it is gone.

<a id="interface-removeHeld"></a>

**`removeHeld`** · `src/frontend/features/pi/outbox.ts:57-61` · function · ×1 files · ×1 uses

```ts
export function removeHeld(sessionId: string, ids: readonly string[])
```

<a id="interface-takeBack"></a>

**`takeBack`** · `src/frontend/features/pi/outbox.ts:98-107` · function · ×1 files · ×1 uses

```ts
export function takeBack(taken: readonly HeldMessage[], queue: { steering: string[]; followUp: string[] }): string[]
```

For the draft after an abort: `queue` (Pi's queue it cleared), then the texts of `taken` (the held messages) it does not hold.

<a id="interface-takeHeld"></a>

**`takeHeld`** · `src/frontend/features/pi/outbox.ts:64-68` · function · ×1 files · ×1 uses

```ts
export function takeHeld(sessionId: string): readonly HeldMessage[]
```

Empty the session's held messages and return them.

<a id="interface-useHeld"></a>

**`useHeld`** · `src/frontend/features/pi/outbox.ts:115-117` · function · ×1 files · ×1 uses

```ts
export function useHeld(sessionId: string): readonly HeldMessage[]
```

The held messages of `sessionId`, re-rendering on change.

<a id="interface-HeldMode"></a>

**`HeldMode`** · `src/frontend/features/pi/outbox.ts:14` · type · ×0 files · ×0 uses

```ts
export type HeldMode
```

<a id="interface-HeldState"></a>

**`HeldState`** · `src/frontend/features/pi/outbox.ts:13` · type · ×0 files · ×0 uses

```ts
export type HeldState
```

Messages sent while a run streams, held in browser memory until pi-host confirms them (queue snapshot or the user message in the session).

- `sending`: not confirmed yet. Not `dispatched` means the socket was down, it is flushed in order on reconnect
- `queued`: Pi accepted it as `mode`, its confirming event is still to come
- `failed` ("not sent"): refused, or its delivery is uncertain after a drop. Never resent except by the user's Retry
- Plain module state per session, it outlives a remounted tab and dies with the page

<a id="interface-clearOutbox"></a>

**`clearOutbox`** · `src/frontend/features/pi/outbox.ts:120-123` · function · ×0 files · ×0 uses

```ts
export function clearOutbox()
```

Test reset.
