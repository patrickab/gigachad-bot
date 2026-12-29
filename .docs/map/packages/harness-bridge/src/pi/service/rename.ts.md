# `packages/harness-bridge/src/pi/service/rename.ts`

Operation group of the Pi service that renames a session as Pi's own `/name` command does.

Consumes:
- The recorded-change helper, which applies a change through a live Pi process or as entries of the session file
- The declared methods and capability `rename`

Provides:
- The `sessions.rename` method: line breaks become spaces, the name is trimmed, and a blank one rejects `invalid_input`

## Directory

- [`packages/harness-bridge/src/pi/service/`](../service.md)

## Imports

- [`packages/harness-bridge/src/pi/service/recordedChange.ts`](recordedChange.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)
- [`packages/harness-bridge/src/pi/wire/operations.ts`](../wire/operations.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`default`](#interface-default) | unknown | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/rename.ts:23` |

<a id="interface-default"></a>

**`default`** · `packages/harness-bridge/src/pi/service/rename.ts:23` · unknown · ×1 files · ×1 uses
