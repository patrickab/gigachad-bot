# `packages/harness-bridge/src/pi/service/setAgent.ts`

Replaces a session's agent setup, such as its prompt and tools, for the Pi processes started from then on.

Consumes:
- The same definition check that creating a session uses
- The system prompt file the session's last launch wrote, to see whether a context file's text changed since

Provides:
- A stored setup that every Pi process started afterwards loads
- An idle process never serves another turn with outdated context file texts once the setup is replaced, even by an equal one
- The service methods for `createSession` and `setAgent` of a definition with a connector's server

Invariants:
- Nothing is stored before the session and the definition passed their checks, so a refusal keeps the old setup

Facts:
- An idle Pi process is closed only when the new setup differs from the stored one in more than `extras.agentDirFiles`, or the resolved system prompt differs from the launched one: copied files can change with every turn of a terminal Pi and would cold-start the session each time
- Comparing definitions alone misses an edited context file, since a definition holds only its path
- A process running a turn keeps its old setup and is not closed by this change when the turn ends
- A terminal Pi holding the session does not refuse the change, since the session file is not written
- Connector definitions have methods of their own so that an older service rejects them `outdated` instead of ignoring `signIn` and reaching the server without the login

## Directory

- [`packages/harness-bridge/src/pi/service/`](../service.md)

## Imports

- [`packages/harness-bridge/src/pi/definition.ts`](../definition.ts.md)
- [`packages/harness-bridge/src/pi/service/lifecycle.ts`](lifecycle.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)
- [`packages/harness-bridge/src/pi/service/sessions.ts`](sessions.ts.md)
- [`packages/harness-bridge/src/pi/wire/operations.ts`](../wire/operations.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)
- [`packages/harness-bridge/src/pi/service/toolLimit.ts`](toolLimit.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`default`](#interface-default) | unknown | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/setAgent.ts:45` |
| [`replaceSetup`](#interface-replaceSetup) | function | ×1 | ×2 | Rejects what `createSession` rejects and then keeps the old setup; a running turn keeps it too. | `packages/harness-bridge/src/pi/service/setAgent.ts:24-34` |

<a id="interface-default"></a>

**`default`** · `packages/harness-bridge/src/pi/service/setAgent.ts:45` · unknown · ×1 files · ×1 uses

<a id="interface-replaceSetup"></a>

**`replaceSetup`** · `packages/harness-bridge/src/pi/service/setAgent.ts:24-34` · function · ×1 files · ×2 uses

```ts
export async function replaceSetup(sessions: Sessions, { id, agent }: SetAgentInput): Promise<void>
```

Rejects what `createSession` rejects and then keeps the old setup; a running turn keeps it too.
