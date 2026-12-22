# `packages/harness-bridge/src/pi/runHooks.ts`

Client-side run hooks of one Pi engine connection, built on the engine's own events, transcript and service long polls.

ConnectionRunHooks keeps a session follower (event stream with resume, run-end and usage reporting) and a tool-call decider (long poll of waiting gated calls) per hooked session. It acts only through the Engine's own operations plus the service methods runUsage.next and toolHooks.*.

Consumes:
- Engine operations (events, getSession, send, interrupt, transcript, contextUsage)
- ServiceClient calls to service/runUsage.ts and service/toolHooks.ts

Provides:
- ConnectionRunHooks (createHookedSession, attach, close)

Invariants:
- A failed registration after createSession deletes the new session again
- Event stream resumes from its last cursor up to MAX_RESUME_ATTEMPTS

Facts:
- Private oneLine, answerOrFallback, ignoringFailure, sendNextRun, deliverUsage loop and the three decision constants duplicate t3/runHooks.ts
- createHookedSession recomputes toolGate inline instead of sharing t3's toolGateOf

## Directory

- [`packages/harness-bridge/src/pi/`](../pi.md)

## Imports

- [`packages/harness-bridge/src/pi/client.ts`](client.ts.md)
- [`packages/harness-bridge/src/pi/launch.ts`](launch.ts.md)
- [`packages/harness-bridge/src/pi/service/runUsage.ts`](service/runUsage.ts.md)
- [`packages/harness-bridge/src/pi/service/toolHooks.ts`](service/toolHooks.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/engine.ts`](engine.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ConnectionRunHooks`](#interface-ConnectionRunHooks) | class | ×1 | ×2 |  | `packages/harness-bridge/src/pi/runHooks.ts:68-151` |

<a id="interface-ConnectionRunHooks"></a>

**`ConnectionRunHooks`** · `packages/harness-bridge/src/pi/runHooks.ts:68-151` · class · ×1 files · ×2 uses

```ts
export class ConnectionRunHooks
```
