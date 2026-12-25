# `packages/harness-bridge/src/pi/service/setAgent.ts`

Replaces a session's agent setup, such as its prompt and tools, for the Pi processes started from then on.

Consumes:
- The same definition check that creating a session uses

Provides:
- A stored setup that every Pi process started afterwards loads

Invariants:
- Nothing is stored before the session and the definition passed their checks, so a refusal keeps the old setup

Facts:
- An idle Pi process is closed only when the new setup differs from the stored one in more than `extras.agentDirFiles`: copied files can change with every turn of a terminal Pi and would cold-start the session each time
- A process running a turn keeps its old setup and is not closed by this change when the turn ends
- A terminal Pi holding the session does not refuse the change, since the session file is not written

## Directory

- [`packages/harness-bridge/src/pi/service/`](../service.md)

## Imports

- [`packages/harness-bridge/src/pi/definition.ts`](../definition.ts.md)
- [`packages/harness-bridge/src/pi/service/lifecycle.ts`](lifecycle.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)
- [`packages/harness-bridge/src/pi/service/sessions.ts`](sessions.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/engine.ts`](../engine.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)
- [`packages/harness-bridge/src/pi/service/toolLimit.ts`](toolLimit.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SET_AGENT_METHODS`](#interface-SET_AGENT_METHODS) | constant | ×1 | ×1 | The service method of the `Engine` operation of the same name; input `{ id, agent }`. | `packages/harness-bridge/src/pi/service/setAgent.ts:26-28` |
| [`SetAgentInput`](#interface-SetAgentInput) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/setAgent.ts:30` |
| [`default`](#interface-default) | unknown | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/setAgent.ts:59` |
| [`replaceSetup`](#interface-replaceSetup) | function | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/setAgent.ts:42-49` |

<a id="interface-SET_AGENT_METHODS"></a>

**`SET_AGENT_METHODS`** · `packages/harness-bridge/src/pi/service/setAgent.ts:26-28` · constant · ×1 files · ×1 uses

```ts
export const SET_AGENT_METHODS
```

The service method of the `Engine` operation of the same name; input `{ id, agent }`.

<a id="interface-SetAgentInput"></a>

**`SetAgentInput`** · `packages/harness-bridge/src/pi/service/setAgent.ts:30` · type · ×1 files · ×1 uses

```ts
export type SetAgentInput
```

<a id="interface-default"></a>

**`default`** · `packages/harness-bridge/src/pi/service/setAgent.ts:59` · unknown · ×1 files · ×1 uses

<a id="interface-replaceSetup"></a>

**`replaceSetup`** · `packages/harness-bridge/src/pi/service/setAgent.ts:42-49` · function · ×1 files · ×1 uses

```ts
export async function replaceSetup(sessions: Sessions, { id, agent }: SetAgentInput): Promise<void>
```
