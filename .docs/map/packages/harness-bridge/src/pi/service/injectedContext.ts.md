# `packages/harness-bridge/src/pi/service/injectedContext.ts`

Pi service operation group for injectContext: delivers an injection to a running or idle Pi session.

Uses the engine's extension command. Keeps unread injections per running turn and redelivers them when the turn ends, so an injection is never lost and never given twice. Stored as a harness-bridge.injected-context custom message that the transcript reader maps to context_injected.

Consumes:
- piExtension.ts INJECT_COMMAND
- Sessions turns, writer lock, LiveSession events
- sourceOf from src/values.ts (the same rule the transcript reader applies to stored injections)

Provides:
- INJECTED_CONTEXT_METHODS and the operation group

Invariants:
- Unread list lives in service memory only: a restart forgets unread injections

## Directory

- [`packages/harness-bridge/src/pi/service/`](../service.md)

## Imports

- [`packages/harness-bridge/src/pi/ids.ts`](../ids.ts.md)
- [`packages/harness-bridge/src/pi/piExtension.ts`](../piExtension.ts.md)
- [`packages/harness-bridge/src/pi/piProcess.ts`](../piProcess.ts.md)
- [`packages/harness-bridge/src/pi/service/liveSession.ts`](liveSession.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)
- [`packages/harness-bridge/src/pi/service/sessions.ts`](sessions.ts.md)
- [`packages/harness-bridge/src/pi/service/turnControl.ts`](turnControl.ts.md)
- [`packages/harness-bridge/src/pi/transcriptItems.ts`](../transcriptItems.ts.md)
- [`packages/harness-bridge/src/values.ts`](../../values.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/engine.ts`](../engine.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`INJECTED_CONTEXT_METHODS`](#interface-INJECTED_CONTEXT_METHODS) | constant | ×1 | ×1 | The service method of the `Engine` operation of the same name; input `{ id, ...InjectedContext }`. | `packages/harness-bridge/src/pi/service/injectedContext.ts:43-45` |
| [`default`](#interface-default) | unknown | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/injectedContext.ts:72` |

<a id="interface-INJECTED_CONTEXT_METHODS"></a>

**`INJECTED_CONTEXT_METHODS`** · `packages/harness-bridge/src/pi/service/injectedContext.ts:43-45` · constant · ×1 files · ×1 uses

```ts
export const INJECTED_CONTEXT_METHODS
```

The service method of the `Engine` operation of the same name; input `{ id, ...InjectedContext }`.

<a id="interface-default"></a>

**`default`** · `packages/harness-bridge/src/pi/service/injectedContext.ts:72` · unknown · ×1 files · ×1 uses
