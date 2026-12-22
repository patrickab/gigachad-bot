# `src/pi/service/injectedContext.ts`

Injects context into a running or idle session as a custom message through the engine's extension command.

Pi's RPC has no command that adds a custom message, so the injection is a `/<INJECT_COMMAND> {json}` prompt to the engine's extension, steered into a run once `agent_start` showed the run began, or appended idle. It tracks unread injections so none is lost or given twice across interrupts, errors and exits.

Consumes:
- Pi `prompt` with the inject extension command, `clear_queue`
- Pi events agent_start and message_end (custom message details matched by JSON equality)
- TurnControl.onDroppingUnreadCustomMessages
- Sessions.runTurn, writeThroughPi

Provides:
- INJECTED_CONTEXT_METHODS.injectContext (context.inject)

Invariants:
- Unread injections live in memory only; a service restart forgets them
- An interrupted turn keeps its unread injections without a turn

## Directory

- [`src/pi/service/`](../service.md)

## Imports

- [`src/pi/ids.ts`](../ids.ts.md)
- [`src/pi/piExtension.ts`](../piExtension.ts.md)
- [`src/pi/piProcess.ts`](../piProcess.ts.md)
- [`src/pi/service/liveSession.ts`](liveSession.ts.md)
- [`src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)
- [`src/pi/service/sessions.ts`](sessions.ts.md)
- [`src/pi/service/turnControl.ts`](turnControl.ts.md)
- [`src/pi/transcriptItems.ts`](../transcriptItems.ts.md)

## Imported by

- [`src/pi/engine.ts`](../engine.ts.md)
- [`src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`INJECTED_CONTEXT_METHODS`](#interface-INJECTED_CONTEXT_METHODS) | constant | ×1 | ×1 | The service method of the `Engine` operation of the same name; input `{ id, ...InjectedContext }`. | `src/pi/service/injectedContext.ts:43-45` |
| [`default`](#interface-default) | unknown | ×1 | ×1 |  | `src/pi/service/injectedContext.ts:72` |

<a id="interface-INJECTED_CONTEXT_METHODS"></a>

**`INJECTED_CONTEXT_METHODS`** · `src/pi/service/injectedContext.ts:43-45` · constant · ×1 files · ×1 uses

```ts
export const INJECTED_CONTEXT_METHODS
```

The service method of the `Engine` operation of the same name; input `{ id, ...InjectedContext }`.

<a id="interface-default"></a>

**`default`** · `src/pi/service/injectedContext.ts:72` · unknown · ×1 files · ×1 uses
