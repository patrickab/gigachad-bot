# `packages/harness-bridge/src/pi/service/resourceUsage.ts`

Operation group of the Pi service that answers what a session's running Pi process and its children used.

Consumes:
- The session's live Pi process, which measures the usage
- The declared methods and capability `resourceUsage`

Provides:
- The `sessions.resourceUsage` method: `null` while the session has no live process; an unknown session is refused first

## Directory

- [`packages/harness-bridge/src/pi/service/`](../service.md)

## Imports

- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)
- [`packages/harness-bridge/src/pi/wire/operations.ts`](../wire/operations.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`default`](#interface-default) | unknown | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/resourceUsage.ts:15` |

<a id="interface-default"></a>

**`default`** · `packages/harness-bridge/src/pi/service/resourceUsage.ts:15` · unknown · ×1 files · ×1 uses
