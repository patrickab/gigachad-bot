# `packages/harness-bridge/src/pi/service/commands.ts`

Lists the slash commands, prompt templates and skills a Pi session offers, and runs one by name.

Consumes:
- Pi's own command listing, asked of the session's Pi process, which is started when none runs

Provides:
- The command list without the engine's internal commands, so running one by name is refused as unknown; a message whose text starts with such a command is not filtered
- A prompt template or skill runs as a turn of its own and answers that turn; it is refused while a turn runs
- An extension command runs at once, also during a turn, and answers no turn

Invariants:
- Outside a running turn an extension command goes through the writer lock, since its handler may write the session file
- During a running turn it is sent directly: that turn already holds the lock for the same Pi process
- A listing that starts the Pi process holds the writer lock until Pi answered it; released earlier, Pi's start-up entries count as another writer's and the next write can be refused as open elsewhere

Facts:
- Listing can be refused as open elsewhere when no Pi process runs yet, because starting one may append to the session file
- While a Pi process lives, listing asks it directly and does not wait for a running turn
- A run that an extension command's handler starts is a turn of its own, tracked by the shared session state, not answered here
- Each run costs one listing first, to reject an unknown name

## Directory

- [`packages/harness-bridge/src/pi/service/`](../service.md)

## Imports

- [`packages/harness-bridge/src/pi/piExtension.ts`](../piExtension.ts.md)
- [`packages/harness-bridge/src/pi/service/liveSession.ts`](liveSession.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)
- [`packages/harness-bridge/src/pi/service/sessions.ts`](sessions.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/engine.ts`](../engine.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`COMMAND_METHODS`](#interface-COMMAND_METHODS) | constant | ×1 | ×2 | The service methods of the `Engine` operations of the same name; inputs `{ id }` and `{ id, name, args? }`. | `packages/harness-bridge/src/pi/service/commands.ts:25-28` |
| [`default`](#interface-default) | unknown | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/commands.ts:44` |

<a id="interface-COMMAND_METHODS"></a>

**`COMMAND_METHODS`** · `packages/harness-bridge/src/pi/service/commands.ts:25-28` · constant · ×1 files · ×2 uses

```ts
export const COMMAND_METHODS
```

The service methods of the `Engine` operations of the same name; inputs `{ id }` and `{ id, name, args? }`.

<a id="interface-default"></a>

**`default`** · `packages/harness-bridge/src/pi/service/commands.ts:44` · unknown · ×1 files · ×1 uses
