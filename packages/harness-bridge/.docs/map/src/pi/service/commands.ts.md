# `src/pi/service/commands.ts`

Lists a session's harness commands from Pi's `get_commands` and runs them, extension commands at once.

The list is Pi's `get_commands` minus the engine's own extension commands; running an extension command sends a `/name args` prompt that Pi executes immediately, also during a turn, while prompt templates and skills run as a turn of their own.

Consumes:
- Pi `get_commands` ({name, description?, source})
- Pi `prompt` with `/name args`
- ENGINE_COMMANDS from piExtension.ts
- Sessions.writeThroughPi, send

Provides:
- COMMAND_METHODS commands.list and commands.run

Invariants:
- A name not in the listing rejects not_found
- An extension command answers null and starts no tracked turn

Facts:
- Pi's `sourceInfo` field of a command is not read

## Directory

- [`src/pi/service/`](../service.md)

## Imports

- [`src/pi/piExtension.ts`](../piExtension.ts.md)
- [`src/pi/service/liveSession.ts`](liveSession.ts.md)
- [`src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)
- [`src/pi/service/sessions.ts`](sessions.ts.md)

## Imported by

- [`src/pi/engine.ts`](../engine.ts.md)
- [`src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`COMMAND_METHODS`](#interface-COMMAND_METHODS) | constant | ×1 | ×2 | The service methods of the `Engine` operations of the same name; inputs `{ id }` and `{ id, name, args? }`. | `src/pi/service/commands.ts:25-28` |
| [`default`](#interface-default) | unknown | ×1 | ×1 |  | `src/pi/service/commands.ts:44` |

<a id="interface-COMMAND_METHODS"></a>

**`COMMAND_METHODS`** · `src/pi/service/commands.ts:25-28` · constant · ×1 files · ×2 uses

```ts
export const COMMAND_METHODS
```

The service methods of the `Engine` operations of the same name; inputs `{ id }` and `{ id, name, args? }`.

<a id="interface-default"></a>

**`default`** · `src/pi/service/commands.ts:44` · unknown · ×1 files · ×1 uses
