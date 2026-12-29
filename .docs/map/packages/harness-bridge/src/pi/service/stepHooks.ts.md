# `packages/harness-bridge/src/pi/service/stepHooks.ts`

Holds an agent's run after each tool step until a connected client decides whether it continues or stops.

Part of the Pi engine's background service, behind the step hook (`afterStep`) a caller can attach to a session. It catches the request Pi's extension makes between two model calls, keeps it waiting, and hands it to clients that poll for it.

Consumes:
- The steer opening that `TurnControl` intercepts, whose placeholder carries the step's tool calls
- A per-session marker file under `<stateDir>/step-hooks/`, written at session creation
- The waiting-ask store shared with tool hooks, which offers asks by long poll and ends them with their turn, Pi process or session

Provides:
- Service methods to ask whether a session is hooked, long-poll for a waiting step and decide it
- A waiting step survives its client's connection and can be decided by another one
- A step nobody polled for during 5 minutes interrupts its turn

Invariants:
- At most one step waits per session, as Pi blocks on it

State:
- Waiting steps and last poll times live in the service's memory

Facts:
- The grace period is measured with `Date.now` from the later of the step's arrival and the last poll, checked every second
- A poll is recorded when it arrives, so a client that keeps long-polling keeps its step alive
- A hooked session is created by the ordinary session creation, not by a method of this group

## Directory

- [`packages/harness-bridge/src/pi/service/`](../service.md)

## Imports

- [`packages/harness-bridge/src/files.ts`](../../files.ts.md)
- [`packages/harness-bridge/src/pi/ids.ts`](../ids.ts.md)
- [`packages/harness-bridge/src/pi/piExtension.ts`](../piExtension.ts.md)
- [`packages/harness-bridge/src/pi/piProcess.ts`](../piProcess.ts.md)
- [`packages/harness-bridge/src/pi/service/liveSession.ts`](liveSession.ts.md)
- [`packages/harness-bridge/src/pi/service/server.ts`](server.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)
- [`packages/harness-bridge/src/pi/service/sessions.ts`](sessions.ts.md)
- [`packages/harness-bridge/src/pi/service/turnControl.ts`](turnControl.ts.md)
- [`packages/harness-bridge/src/pi/service/waitingAsks.ts`](waitingAsks.ts.md)
- [`packages/harness-bridge/src/pi/wire/operations.ts`](../wire/operations.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)
- [`packages/harness-bridge/src/pi/service/sessions.ts`](sessions.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`default`](#interface-default) | unknown | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/stepHooks.ts:34` |
| [`writeStepHook`](#interface-writeStepHook) | function | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/stepHooks.ts:40-42` |
| [`STEP_CLIENT_GRACE_MS`](#interface-STEP_CLIENT_GRACE_MS) | constant | ×0 | ×0 | Outlasts a client's reconnect and restart. | `packages/harness-bridge/src/pi/service/stepHooks.ts:21` |

<a id="interface-default"></a>

**`default`** · `packages/harness-bridge/src/pi/service/stepHooks.ts:34` · unknown · ×1 files · ×1 uses

<a id="interface-writeStepHook"></a>

**`writeStepHook`** · `packages/harness-bridge/src/pi/service/stepHooks.ts:40-42` · function · ×1 files · ×1 uses

```ts
export async function writeStepHook(stateDir: string, id: SessionId): Promise<void>
```

<a id="interface-STEP_CLIENT_GRACE_MS"></a>

**`STEP_CLIENT_GRACE_MS`** · `packages/harness-bridge/src/pi/service/stepHooks.ts:21` · constant · ×0 files · ×0 uses

```ts
export const STEP_CLIENT_GRACE_MS
```

Outlasts a client's reconnect and restart.
