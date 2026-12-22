# `packages/harness-bridge/src/pi/service/commands.ts`

Operation group of commands: the session's harness commands (Pi's extension commands, prompt templates and skills) and…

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
