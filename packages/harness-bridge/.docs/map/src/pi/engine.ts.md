# `src/pi/engine.ts`

The Pi engine's `Engine` on one service connection, delegating each operation to a fixed service method.

Every operation an operation group serves is called as it is; only capabilities pi-bare never declares reject unsupported here. `events` of a session scope checks the session (not_found at the first next()) and ends right after that session's `session.deleted`. `createSession` goes through runHooks.ts, which hands its closure the session's tool gate to send in the service's create input.

Consumes:
- ServiceClient (a method an older running service lacks rejects unavailable there)
- service method names of the operation groups
- PI_BARE_CAPABILITIES of sessionMethods.ts
- ConnectionRunHooks.createHookedSession(hooks, create(toolGate))

Provides:
- PiEngine

Invariants:
- diff, browser, answerSecret, importNative, resyncNative always reject unsupported (diffs, browser, secrets, importSessions, resyncSessions); send refuses context blocks always (contextInjection)
- no client-side capability check for a capability a built-in group declares
- the tool gate of a beforeTool session travels in the sessions.create input, never as a later call

## Directory

- [`src/pi/`](../pi.md)

## Imports

- [`src/pi/client.ts`](client.ts.md)
- [`src/pi/runHooks.ts`](runHooks.ts.md)
- [`src/pi/service/checkpoints.ts`](service/checkpoints.ts.md)
- [`src/pi/service/commands.ts`](service/commands.ts.md)
- [`src/pi/service/contextUsage.ts`](service/contextUsage.ts.md)
- [`src/pi/service/dialogs.ts`](service/dialogs.ts.md)
- [`src/pi/service/fork.ts`](service/fork.ts.md)
- [`src/pi/service/images.ts`](service/images.ts.md)
- [`src/pi/service/injectedContext.ts`](service/injectedContext.ts.md)
- [`src/pi/service/marks.ts`](service/marks.ts.md)
- [`src/pi/service/modelSwitch.ts`](service/modelSwitch.ts.md)
- [`src/pi/service/protocol.ts`](service/protocol.ts.md)
- [`src/pi/service/search.ts`](service/search.ts.md)
- [`src/pi/service/sessionDeletion.ts`](service/sessionDeletion.ts.md)
- [`src/pi/service/sessionMethods.ts`](service/sessionMethods.ts.md)
- [`src/pi/service/sessions.ts`](service/sessions.ts.md)
- [`src/pi/service/setAgent.ts`](service/setAgent.ts.md)
- [`src/pi/service/turnControl.ts`](service/turnControl.ts.md)
- [`src/pi/service/usageMeters.ts`](service/usageMeters.ts.md)

## Imported by

- [`src/pi/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PiEngine`](#interface-PiEngine) | class | ×1 | ×1 |  | `src/pi/engine.ts:85-261` |

<a id="interface-PiEngine"></a>

**`PiEngine`** · `src/pi/engine.ts:85-261` · class · ×1 files · ×1 uses

```ts
export class PiEngine implements Engine
```
