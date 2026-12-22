# `src/pi/service/setAgent.ts`

Operation group of setAgent: stores a session's new setup and closes its idle Pi process so the next turn loads it

Checks the session exists and the definition is acceptable, then stores <stateDir>/setups/<id>.json by rename. An idle Pi process of the session is then closed before the call resolves, so a changed setup does not wait out the 30-minute idle window; a process running a turn keeps its old setup until it ends.

Consumes:
- Sessions.getSession, storeSetup, liveSessionOf, runningTurnOf
- validatePiDefinition
- closeProcessUnlessRunning of lifecycle.ts

Provides:
- sessions.setAgent service method; declares no capability

Invariants:
- Nothing is stored before both checks passed, so a refusal keeps the old setup
- The writer lock is taken only when no turn runs, so a running turn never delays setAgent; it is taken by bare id, so a terminal Pi holding the session refuses nothing

## Directory

- [`src/pi/service/`](../service.md)

## Imports

- [`src/pi/definition.ts`](../definition.ts.md)
- [`src/pi/service/lifecycle.ts`](lifecycle.ts.md)
- [`src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)

## Imported by

- [`src/pi/engine.ts`](../engine.ts.md)
- [`src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SET_AGENT_METHODS`](#interface-SET_AGENT_METHODS) | constant | ×1 | ×1 | The service method of the `Engine` operation of the same name; input `{ id, agent }`. | `src/pi/service/setAgent.ts:20-22` |
| [`default`](#interface-default) | unknown | ×1 | ×1 |  | `src/pi/service/setAgent.ts:40` |

<a id="interface-SET_AGENT_METHODS"></a>

**`SET_AGENT_METHODS`** · `src/pi/service/setAgent.ts:20-22` · constant · ×1 files · ×1 uses

```ts
export const SET_AGENT_METHODS
```

The service method of the `Engine` operation of the same name; input `{ id, agent }`.

<a id="interface-default"></a>

**`default`** · `src/pi/service/setAgent.ts:40` · unknown · ×1 files · ×1 uses
