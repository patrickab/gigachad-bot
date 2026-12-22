# `src/pi/runHooks.ts`

Client-side run hooks of one Pi engine connection: onRunEnd, onUsage and beforeTool fed by events and long polls.

ConnectionRunHooks registers hooks per session; a SessionFollower follows the event stream for run ends and polls runUsage for usage; a ToolCallDecider long-polls toolHooks.next and answers with the registered beforeTool. createSession with hooks deletes the new session again when registration fails.

Consumes:
- Engine operations (events, send, interrupt, transcript, contextUsage) via the engine
- service methods toolHooks.* and runUsage.next over ServiceClient

Provides:
- ConnectionRunHooks (createHookedSession, attach, close)

Invariants:
- a throwing hook counts as its neutral answer (done, continue, continue usage, deny for beforeTool)
- a call this connection could not answer stays waiting in the service and is offered again
- attach requires beforeTool exactly on a gated session
- event stream and poll resume after a lost connection, at most MAX_RESUME_ATTEMPTS in a row

Facts:
- Repeats helpers and the usage-coalescing loop of src/t3/runHooks.ts (oneLine, answerOrFallback, ignoringFailure, decision constants, sendNextRun, deliverUsage)
- endedTurns set is never pruned

## Directory

- [`src/pi/`](../pi.md)

## Imports

- [`src/pi/client.ts`](client.ts.md)
- [`src/pi/launch.ts`](launch.ts.md)
- [`src/pi/service/runUsage.ts`](service/runUsage.ts.md)
- [`src/pi/service/toolHooks.ts`](service/toolHooks.ts.md)

## Imported by

- [`src/pi/engine.ts`](engine.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ConnectionRunHooks`](#interface-ConnectionRunHooks) | class | ×1 | ×2 |  | `src/pi/runHooks.ts:68-151` |

<a id="interface-ConnectionRunHooks"></a>

**`ConnectionRunHooks`** · `src/pi/runHooks.ts:68-151` · class · ×1 files · ×2 uses

```ts
export class ConnectionRunHooks
```
